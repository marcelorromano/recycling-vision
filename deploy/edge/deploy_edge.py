"""Deploy the public edge for the waste detection model.

Architecture this script builds:

    Browser ──HTTPS──▶ CloudFront ──▶ S3 (private, static site)
        │
        └──POST /detect──▶ API Gateway (HTTP API, CORS + throttling)
                                 │
                                 ▼
                            Lambda (IAM role scoped to
                                    sagemaker:InvokeEndpoint)
                                 │
                                 ▼
                        SageMaker Serverless endpoint

Everything is created idempotently: running it twice reuses what already exists
and only pushes the new Lambda code / site files.

Usage:
    python deploy/edge/deploy_edge.py --profile recycling
    python deploy/edge/deploy_edge.py --profile recycling --allowed-origin https://my.site
"""

import argparse
import io
import json
import time
import zipfile
from pathlib import Path

import boto3

EDGE_DIR = Path(__file__).resolve().parent
LAMBDA_DIR = EDGE_DIR / "lambda"
SITE_DIR = EDGE_DIR / "site"

LAMBDA_NAME = "recycling-vision-detect"
ROLE_NAME = "recycling-vision-lambda-role"
ROLE_POLICY_NAME = "invoke-sagemaker-endpoint"
API_NAME = "recycling-vision-api"
BUCKET_PREFIX = "recycling-vision-site"
OAC_NAME = "recycling-vision-oac"
DISTRIBUTION_COMMENT = "recycling-vision static site"
ORIGIN_ID = "s3-recycling-vision-site"

CONTENT_TYPES = {
    "html": "text/html; charset=utf-8",
    "css": "text/css; charset=utf-8",
    "js": "application/javascript; charset=utf-8",
    "svg": "image/svg+xml",
    "ico": "image/x-icon",
}


def ensure_role(iam, account_id: str, region: str, endpoint_arn: str) -> str:
    """Create (or reuse) the Lambda role with least-privilege permissions."""
    trust_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "lambda.amazonaws.com"},
                "Action": "sts:AssumeRole",
            }
        ],
    }

    try:
        role = iam.create_role(
            RoleName=ROLE_NAME,
            AssumeRolePolicyDocument=json.dumps(trust_policy),
            Description="Lets the recycling-vision Lambda invoke one SageMaker endpoint",
        )["Role"]
        print(f"   IAM role created: {ROLE_NAME}")
    except iam.exceptions.EntityAlreadyExistsException:
        role = iam.get_role(RoleName=ROLE_NAME)["Role"]
        print(f"   IAM role reused: {ROLE_NAME}")

    # Least privilege: invoke ONE endpoint + write its own logs. Nothing else.
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "InvokeOnlyThisEndpoint",
                "Effect": "Allow",
                "Action": ["sagemaker:InvokeEndpoint"],
                "Resource": endpoint_arn,
            },
            {
                "Sid": "WriteOwnLogs",
                "Effect": "Allow",
                "Action": [
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents",
                ],
                "Resource": (
                    f"arn:aws:logs:{region}:{account_id}:log-group:/aws/lambda/{LAMBDA_NAME}*"
                ),
            },
        ],
    }
    iam.put_role_policy(
        RoleName=ROLE_NAME,
        PolicyName=ROLE_POLICY_NAME,
        PolicyDocument=json.dumps(policy),
    )
    print(f"   inline policy set: sagemaker:InvokeEndpoint on {endpoint_arn.rsplit('/', 1)[-1]} only")
    return role["Arn"]


def build_lambda_zip() -> bytes:
    """Zip handler.py in memory - the function only needs boto3 (provided)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(LAMBDA_DIR / "handler.py", "handler.py")
    return buffer.getvalue()


def ensure_lambda(lam, role_arn: str, code: bytes, endpoint_name: str, allowed_origin: str) -> str:
    """Create or update the proxy Lambda; returns its ARN."""
    environment = {
        "Variables": {
            "SAGEMAKER_ENDPOINT_NAME": endpoint_name,
            "ALLOWED_ORIGIN": allowed_origin,
            "MAX_IMAGE_BYTES": str(5 * 1024 * 1024),
        }
    }

    try:
        # IAM is eventually consistent: a role created seconds ago may not be
        # assumable by Lambda yet, which surfaces as InvalidParameterValue.
        function = None
        for attempt in range(1, 7):
            try:
                function = lam.create_function(
                    FunctionName=LAMBDA_NAME,
                    Runtime="python3.12",
                    Role=role_arn,
                    Handler="handler.handler",
                    Code={"ZipFile": code},
                    Timeout=30,
                    MemorySize=256,
                    Environment=environment,
                    Description="Proxy: API Gateway -> SageMaker waste detection endpoint",
                )
                break
            except lam.exceptions.InvalidParameterValueException as exc:
                if "cannot be assumed" not in str(exc) or attempt == 6:
                    raise
                print(f"   IAM role still propagating, retrying ({attempt}/6)...")
                time.sleep(5)

        print(f"   Lambda created: {LAMBDA_NAME}")
        lam.get_waiter("function_active_v2").wait(FunctionName=LAMBDA_NAME)
        return function["FunctionArn"]
    except lam.exceptions.ResourceConflictException:
        lam.update_function_code(FunctionName=LAMBDA_NAME, ZipFile=code)
        lam.get_waiter("function_updated_v2").wait(FunctionName=LAMBDA_NAME)
        lam.update_function_configuration(
            FunctionName=LAMBDA_NAME,
            Role=role_arn,
            Environment=environment,
            Timeout=30,
            MemorySize=256,
        )
        lam.get_waiter("function_updated_v2").wait(FunctionName=LAMBDA_NAME)
        print(f"   Lambda updated: {LAMBDA_NAME}")
        return lam.get_function(FunctionName=LAMBDA_NAME)["Configuration"]["FunctionArn"]


def ensure_api(apigw, lam, function_arn: str, region: str, account_id: str,
               allowed_origins: list, rate: float, burst: int) -> tuple:
    """Create or reuse the HTTP API, its routes, CORS and throttling."""
    cors = {
        "AllowOrigins": allowed_origins,
        "AllowMethods": ["GET", "POST", "OPTIONS"],
        "AllowHeaders": ["content-type"],
        "MaxAge": 3600,
    }

    api = next((a for a in apigw.get_apis()["Items"] if a["Name"] == API_NAME), None)
    if api is None:
        api = apigw.create_api(
            Name=API_NAME,
            ProtocolType="HTTP",
            Description="Public edge for the waste detection model",
            CorsConfiguration=cors,
        )
        print(f"   HTTP API created: {api['ApiId']}")
    else:
        apigw.update_api(ApiId=api["ApiId"], CorsConfiguration=cors)
        print(f"   HTTP API reused: {api['ApiId']}")

    api_id = api["ApiId"]
    integration_uri = (
        f"arn:aws:apigateway:{region}:lambda:path/2015-03-31/functions/"
        f"{function_arn}/invocations"
    )

    integrations = apigw.get_integrations(ApiId=api_id)["Items"]
    if integrations:
        integration_id = integrations[0]["IntegrationId"]
        apigw.update_integration(
            ApiId=api_id,
            IntegrationId=integration_id,
            IntegrationUri=integration_uri,
            PayloadFormatVersion="2.0",
        )
    else:
        integration_id = apigw.create_integration(
            ApiId=api_id,
            IntegrationType="AWS_PROXY",
            IntegrationUri=integration_uri,
            PayloadFormatVersion="2.0",
            TimeoutInMillis=30000,
        )["IntegrationId"]

    existing_routes = {r["RouteKey"] for r in apigw.get_routes(ApiId=api_id)["Items"]}
    for route_key in ("POST /detect", "GET /health"):
        if route_key in existing_routes:
            print(f"   route exists: {route_key}")
            continue
        apigw.create_route(
            ApiId=api_id, RouteKey=route_key, Target=f"integrations/{integration_id}"
        )
        print(f"   route created: {route_key}")

    stage_settings = {"ThrottlingRateLimit": rate, "ThrottlingBurstLimit": burst}
    try:
        apigw.create_stage(
            ApiId=api_id,
            StageName="$default",
            AutoDeploy=True,
            DefaultRouteSettings=stage_settings,
            Description="Cost protection: caps how fast the public API can be called",
        )
        print(f"   stage $default created (throttle {rate}/s, burst {burst})")
    except apigw.exceptions.ConflictException:
        apigw.update_stage(
            ApiId=api_id, StageName="$default", DefaultRouteSettings=stage_settings
        )
        print(f"   stage $default throttling updated ({rate}/s, burst {burst})")

    # Allow this API (and only this one) to invoke the Lambda
    try:
        lam.add_permission(
            FunctionName=LAMBDA_NAME,
            StatementId="apigateway-invoke",
            Action="lambda:InvokeFunction",
            Principal="apigateway.amazonaws.com",
            SourceArn=f"arn:aws:execute-api:{region}:{account_id}:{api_id}/*/*",
        )
        print("   lambda permission granted to the API")
    except lam.exceptions.ResourceConflictException:
        print("   lambda permission already present")

    return api_id, api["ApiEndpoint"].rstrip("/")


def ensure_bucket(s3, bucket: str, region: str) -> None:
    """Create the site bucket and keep it private (CloudFront reads via OAC)."""
    try:
        s3.head_bucket(Bucket=bucket)
        print(f"   bucket reused: {bucket}")
    except s3.exceptions.ClientError:
        params = {"Bucket": bucket}
        if region != "us-east-1":
            params["CreateBucketConfiguration"] = {"LocationConstraint": region}
        s3.create_bucket(**params)
        print(f"   bucket created: {bucket}")

    s3.put_public_access_block(
        Bucket=bucket,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    )
    print("   public access blocked - only CloudFront (OAC) can read it")


def get_model_version() -> str:
    """Read the deployed model's version from the ONNX metadata."""
    import onnxruntime as ort

    model_path = EDGE_DIR.parent.parent / "models" / "most_recent.onnx"
    if not model_path.exists():
        return "unknown"
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    return session.get_modelmeta().custom_metadata_map.get("model_version", "unknown")


def upload_site(s3, bucket: str, api_endpoint: str, model_version: str) -> None:
    """Upload the static files plus a generated config.js with the API URL."""
    config = (
        "// Generated by deploy/edge/deploy_edge.py - do not edit by hand.\n"
        "window.APP_CONFIG = {\n"
        f'  detectUrl: "{api_endpoint}/detect",\n'
        f'  healthUrl: "{api_endpoint}/health",\n'
        f'  modelVersion: "{model_version}",\n'
        "};\n"
    )

    for path in sorted(SITE_DIR.iterdir()):
        if not path.is_file() or path.name == "config.js":
            continue
        s3.put_object(
            Bucket=bucket,
            Key=path.name,
            Body=path.read_bytes(),
            ContentType=CONTENT_TYPES.get(path.suffix.lstrip("."), "application/octet-stream"),
            CacheControl="public, max-age=300",
        )
        print(f"   uploaded: {path.name}")

    s3.put_object(
        Bucket=bucket,
        Key="config.js",
        Body=config.encode("utf-8"),
        ContentType=CONTENT_TYPES["js"],
        CacheControl="no-store",
    )
    print("   uploaded: config.js (points the site at the API)")


def ensure_oac(cf) -> str:
    """Create (or reuse) the Origin Access Control that signs S3 requests."""
    items = cf.list_origin_access_controls()["OriginAccessControlList"].get("Items", [])
    for item in items:
        if item["Name"] == OAC_NAME:
            print(f"   OAC reused: {OAC_NAME}")
            return item["Id"]

    oac = cf.create_origin_access_control(
        OriginAccessControlConfig={
            "Name": OAC_NAME,
            "Description": "Signs CloudFront -> S3 requests for the static site",
            "OriginAccessControlOriginType": "s3",
            "SigningBehavior": "always",
            "SigningProtocol": "sigv4",
        }
    )["OriginAccessControl"]
    print(f"   OAC created: {OAC_NAME}")
    return oac["Id"]


def ensure_distribution(cf, bucket: str, region: str, oac_id: str) -> tuple:
    """Create (or reuse) the CloudFront distribution in front of the bucket."""
    for dist in cf.list_distributions().get("DistributionList", {}).get("Items", []):
        if dist.get("Comment") == DISTRIBUTION_COMMENT:
            print(f"   distribution reused: {dist['Id']}")
            return dist["Id"], dist["DomainName"]

    distribution = cf.create_distribution(
        DistributionConfig={
            "CallerReference": f"{DISTRIBUTION_COMMENT}-{int(time.time())}",
            "Comment": DISTRIBUTION_COMMENT,
            "Enabled": True,
            "DefaultRootObject": "index.html",
            "PriceClass": "PriceClass_100",
            "Origins": {
                "Quantity": 1,
                "Items": [
                    {
                        "Id": ORIGIN_ID,
                        "DomainName": f"{bucket}.s3.{region}.amazonaws.com",
                        "OriginAccessControlId": oac_id,
                        "S3OriginConfig": {"OriginAccessIdentity": ""},
                    }
                ],
            },
            "DefaultCacheBehavior": {
                "TargetOriginId": ORIGIN_ID,
                "ViewerProtocolPolicy": "redirect-to-https",
                "AllowedMethods": {
                    "Quantity": 2,
                    "Items": ["GET", "HEAD"],
                    "CachedMethods": {"Quantity": 2, "Items": ["GET", "HEAD"]},
                },
                "ForwardedValues": {"QueryString": False, "Cookies": {"Forward": "none"}},
                "MinTTL": 0,
                "DefaultTTL": 300,
                "MaxTTL": 3600,
                "Compress": True,
            },
        }
    )["Distribution"]
    print(f"   distribution created: {distribution['Id']}")
    return distribution["Id"], distribution["DomainName"]


def allow_cloudfront_to_read(s3, bucket: str, account_id: str, distribution_id: str) -> None:
    """Bucket policy: only THIS distribution may read the objects."""
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "AllowCloudFrontServicePrincipalReadOnly",
                "Effect": "Allow",
                "Principal": {"Service": "cloudfront.amazonaws.com"},
                "Action": "s3:GetObject",
                "Resource": f"arn:aws:s3:::{bucket}/*",
                "Condition": {
                    "StringEquals": {
                        "AWS:SourceArn": (
                            f"arn:aws:cloudfront::{account_id}:distribution/{distribution_id}"
                        )
                    }
                },
            }
        ],
    }
    s3.put_bucket_policy(Bucket=bucket, Policy=json.dumps(policy))
    print(f"   bucket policy: only distribution {distribution_id} may read it")


def invalidate(cf, distribution_id: str) -> None:
    """Drop the edge cache so the new index.html/config.js go live immediately."""
    cf.create_invalidation(
        DistributionId=distribution_id,
        InvalidationBatch={
            "Paths": {"Quantity": 1, "Items": ["/*"]},
            "CallerReference": f"deploy-{int(time.time())}",
        },
    )
    print("   cache invalidation requested (/*)")


def wait_distribution(cf, distribution_id: str, timeout_s: int = 900) -> None:
    """CloudFront takes minutes to propagate to all edge locations."""
    print("   waiting for CloudFront to finish deploying (usually 3-8 min)...")
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        status = cf.get_distribution(Id=distribution_id)["Distribution"]["Status"]
        if status == "Deployed":
            print("   CloudFront is Deployed")
            return
        print(f"   ... {status} ({int(deadline - time.time())}s left)")
        time.sleep(30)
    print("   timed out - the URL usually starts working shortly after anyway")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deploy the public edge: API Gateway + Lambda + CloudFront site"
    )
    parser.add_argument("--profile", default=None, help="AWS CLI profile (SSO: 'recycling')")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--endpoint-name", default="waste-detection-endpoint")
    parser.add_argument("--allowed-origin", default="*", help="CORS origin allowed to call the API")
    parser.add_argument("--throttle-rate", type=float, default=20.0, help="requests per second cap")
    parser.add_argument("--throttle-burst", type=int, default=40)
    parser.add_argument("--skip-wait", action="store_true", help="do not wait for CloudFront")
    args = parser.parse_args()

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    account_id = session.client("sts").get_caller_identity()["Account"]
    iam = session.client("iam")
    lam = session.client("lambda")
    apigw = session.client("apigatewayv2")
    s3 = session.client("s3")
    cf = session.client("cloudfront")

    bucket = f"{BUCKET_PREFIX}-{account_id}"
    endpoint_arn = f"arn:aws:sagemaker:{args.region}:{account_id}:endpoint/{args.endpoint_name}"

    print("1/6 IAM role for the Lambda (least privilege)...")
    role_arn = ensure_role(iam, account_id, args.region, endpoint_arn)

    print("2/6 Lambda function (proxy - the model stays in SageMaker)...")
    function_arn = ensure_lambda(
        lam, role_arn, build_lambda_zip(), args.endpoint_name, args.allowed_origin
    )

    print("3/6 API Gateway HTTP API: routes, CORS, throttling...")
    api_id, api_endpoint = ensure_api(
        apigw, lam, function_arn, args.region, account_id,
        [args.allowed_origin], args.throttle_rate, args.throttle_burst,
    )
    print(f"   api {api_id} -> {api_endpoint}")

    print("4/6 S3 bucket + static site...")
    ensure_bucket(s3, bucket, args.region)
    upload_site(s3, bucket, api_endpoint, get_model_version())

    print("5/6 CloudFront distribution (OAC + HTTPS)...")
    oac_id = ensure_oac(cf)
    distribution_id, domain = ensure_distribution(cf, bucket, args.region, oac_id)
    allow_cloudfront_to_read(s3, bucket, account_id, distribution_id)
    invalidate(cf, distribution_id)
    if not args.skip_wait:
        wait_distribution(cf, distribution_id)

    print("6/6 Edge deployment complete!")
    print()
    print(f"   site   : https://{domain}")
    print(f"   api    : {api_endpoint}/detect")
    print(f"   health : {api_endpoint}/health")


if __name__ == "__main__":
    main()

