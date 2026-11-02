"""Deploy the ONNX model to AWS SageMaker Serverless Inference.

Prerequisites:
    - AWS CLI configured (`aws configure`) with credentials
    - Docker installed and running
    - boto3 installed: `uv add boto3`
    - An IAM role with SageMaker + S3 + ECR permissions

Usage:
    python deploy/sagemaker/deploy.py \\
        --s3-bucket my-bucket \\
        --role-arn arn:aws:iam::123456789012:role/sagemaker-role
"""

import argparse
import base64
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

import boto3

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL = REPO_ROOT / "models" / "most_recent.onnx"
DOCKERFILE = REPO_ROOT / "deploy" / "sagemaker" / "container" / "Dockerfile"

ECR_REPO_NAME = "waste-detection"


def upload_model_to_s3(s3_client, bucket: str, model_path: Path, prefix: str) -> str:
    """Package the ONNX model as model.tar.gz and upload it.

    SageMaker expects ModelDataUrl to point to an archive it can decompress
    (a bare .onnx file is rejected with "Model data archive cannot be
    uncompressed"). The archive contains model.onnx at its root, so it ends up
    at /opt/ml/model/model.onnx inside the container.
    """
    key = f"{prefix}/model.tar.gz"
    with tempfile.TemporaryDirectory() as tmp_dir:
        tar_path = Path(tmp_dir) / "model.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tar:
            tar.add(model_path, arcname="model.onnx")

        s3_client.upload_file(str(tar_path), bucket, key)

    return f"s3://{bucket}/{key}"


def build_and_push_image(ecr_client, region: str, account_id: str) -> str:
    """Build the Docker image and push it to ECR; return the image URI."""
    # Create ECR repo if it does not exist
    try:
        ecr_client.create_repository(repositoryName=ECR_REPO_NAME)
        print(f"ECR repository created: {ECR_REPO_NAME}")
    except ecr_client.exceptions.RepositoryAlreadyExistsException:
        pass

    # Get the ECR auth token and log in.
    # Use --password-stdin: the ECR token is very long and passing it via -p
    # can fail on Windows (and is insecure / triggers a warning).
    auth = ecr_client.get_authorization_token()
    # split(":", 1): the token itself never contains a colon, but the user is
    # always "AWS" - splitting once avoids an unpack ValueError if that changes.
    user, pwd = base64.b64decode(auth["authorizationData"][0]["authorizationToken"]).decode().split(":", 1)
    registry = auth["authorizationData"][0]["proxyEndpoint"].replace("https://", "")

    subprocess.run(
        ["docker", "login", registry, "-u", user, "--password-stdin"],
        input=pwd,
        text=True,
        check=True,
    )

    image_uri = f"{account_id}.dkr.ecr.{region}.amazonaws.com/{ECR_REPO_NAME}:latest"

    # Build and push in one step.
    # SageMaker only accepts the classic Docker manifest media type. Docker
    # Desktop's default output is OCI (containerd image store), so we force
    # Docker media types and disable the provenance attestation:
    #   --provenance=false             removes the OCI index/attestation
    #   --output oci-mediatypes=false  emits application/vnd.docker.* media types
    subprocess.run(
        [
            "docker", "buildx", "build",
            "--platform", "linux/amd64",
            "--provenance=false",
            "-f", str(DOCKERFILE),
            "-t", image_uri,
            "--output", "type=image,oci-mediatypes=false,push=true",
            str(REPO_ROOT),
        ],
        check=True,
    )
    print(f"Image pushed: {image_uri}")
    return image_uri



def create_or_update_endpoint(
    sm_client, model_name: str, image_uri: str, model_data: str, role_arn: str,
    endpoint_name: str, memory_mb: int, max_concurrency: int,
) -> None:
    """Create the SageMaker Model, EndpointConfig and Endpoint (serverless)."""
    sm_client.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "Image": image_uri,
            "ModelDataUrl": model_data,
            # NOTE: CreateModel has NO Entrypoint/Command field. For a custom
            # container SageMaker always runs `docker run <image> serve`, so the
            # image itself must ship an executable `serve` on the PATH (the
            # Dockerfile creates /usr/local/bin/serve). Without it the endpoint
            # fails with: Model entrypoint executable "serve" was not found.
        },
        ExecutionRoleArn=role_arn,
    )
    print(f"Model created: {model_name}")

    config_name = f"{endpoint_name}-config-{int(time.time())}"
    sm_client.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": model_name,
                "ServerlessConfig": {
                    "MemorySizeInMB": memory_mb,
                    "MaxConcurrency": max_concurrency,
                },
            }
        ],
    )
    print(f"Endpoint config created: {config_name}")

    # Create or update the endpoint
    try:
        status = sm_client.describe_endpoint(EndpointName=endpoint_name)["EndpointStatus"]
        print(f"Endpoint already exists (status: {status})")
        if status == "Failed":
            print("Endpoint is in Failed state - deleting and recreating...")
            sm_client.delete_endpoint(EndpointName=endpoint_name)
            sm_client.get_waiter("endpoint_deleted").wait(EndpointName=endpoint_name)
            sm_client.create_endpoint(
                EndpointName=endpoint_name, EndpointConfigName=config_name
            )
            print(f"Endpoint created: {endpoint_name}")
        else:
            sm_client.update_endpoint(
                EndpointName=endpoint_name, EndpointConfigName=config_name
            )
            print(f"Endpoint updated: {endpoint_name}")
    except sm_client.exceptions.ClientError:
        sm_client.create_endpoint(
            EndpointName=endpoint_name, EndpointConfigName=config_name
        )
        print(f"Endpoint created: {endpoint_name}")

    # Wait until the endpoint is InService
    print("Waiting for endpoint to be InService...")
    while True:
        status = sm_client.describe_endpoint(EndpointName=endpoint_name)["EndpointStatus"]
        if status == "InService":
            print(f"Endpoint {endpoint_name} is InService!")
            break
        if status in ("Failed", "RollingBack"):
            raise RuntimeError(f"Endpoint deployment failed with status {status}")
        time.sleep(15)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy waste detection model to SageMaker Serverless")
    parser.add_argument("--s3-bucket", required=True, help="S3 bucket to upload the model to")
    parser.add_argument("--role-arn", required=True, help="SageMaker execution IAM role ARN")
    parser.add_argument("--region", default="us-east-1", help="AWS region")
    parser.add_argument("--profile", default=None, help="AWS CLI profile (e.g. 'recycling' for SSO)")
    parser.add_argument("--endpoint-name", default="waste-detection-endpoint")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL))
    parser.add_argument("--memory-mb", type=int, default=2048)
    parser.add_argument("--max-concurrency", type=int, default=2)
    args = parser.parse_args()

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    s3 = session.client("s3")
    ecr = session.client("ecr")
    sm = session.client("sagemaker")
    sts = session.client("sts")

    account_id = sts.get_caller_identity()["Account"]
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not DOCKERFILE.exists():
        raise FileNotFoundError(f"Dockerfile not found: {DOCKERFILE}")

    print("1/4 Uploading model to S3...")
    model_data = upload_model_to_s3(s3, args.s3_bucket, model_path, "models")

    print("2/4 Building and pushing Docker image to ECR...")
    image_uri = build_and_push_image(ecr, args.region, account_id)

    print("3/4 Creating SageMaker model + endpoint config...")
    model_name = f"waste-detection-{int(time.time())}"
    create_or_update_endpoint(
        sm, model_name, image_uri, model_data, args.role_arn,
        args.endpoint_name, args.memory_mb, args.max_concurrency,
    )

    print("4/4 Deployment complete!")
    print(
        "Invoke with: aws sagemaker-runtime invoke-endpoint "
        f"--endpoint-name {args.endpoint_name} --body fileb://teste.jpg "
        "--content-type image/jpeg out.json"
    )


if __name__ == "__main__":
    main()
