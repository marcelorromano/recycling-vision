"""Tear down the SageMaker Serverless endpoint and its resources.

Run this when you no longer need the endpoint (e.g. after recording a demo)
so you stop any potential costs and no one can invoke the model. To bring
it back, just run deploy.py again.

Note: this deletes the Endpoint, EndpointConfig and Models. It does NOT
delete the S3 bucket, ECR repository or IAM role (those cost pennies/month
and are recreated by deploy.py anyway).

Usage:
    python deploy/sagemaker/teardown.py --endpoint-name waste-detection-endpoint
"""

import argparse

import boto3


def main() -> None:
    parser = argparse.ArgumentParser(description="Delete SageMaker Serverless endpoint resources")
    parser.add_argument("--endpoint-name", default="waste-detection-endpoint")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--profile", default=None, help="AWS CLI profile (e.g. 'recycling' for SSO)")
    args = parser.parse_args()

    sm = boto3.Session(profile_name=args.profile, region_name=args.region).client("sagemaker")
    endpoint_name = args.endpoint_name
    config_name = f"{endpoint_name}-config"

    # Delete the endpoint first
    try:
        sm.delete_endpoint(EndpointName=endpoint_name)
        print(f"Endpoint deleted: {endpoint_name}")
    except sm.exceptions.ClientError as exc:
        print(f"Endpoint {endpoint_name} not found or already deleted ({exc})")

    # Delete endpoint configs created by deploy.py (they carry a timestamp suffix)
    for cfg in sm.list_endpoint_configs(NameContains=endpoint_name)["EndpointConfigs"]:
        config_name = cfg["EndpointConfigName"]
        try:
            sm.delete_endpoint_config(EndpointConfigName=config_name)
            print(f"Endpoint config deleted: {config_name}")
        except sm.exceptions.ClientError as exc:
            print(f"Could not delete config {config_name}: {exc}")

    # Delete models created by deploy.py (named waste-detection-<timestamp>)
    for model in sm.list_models(NameContains="waste-detection")["Models"]:
        model_name = model["ModelName"]
        try:
            sm.delete_model(ModelName=model_name)
            print(f"Model deleted: {model_name}")
        except sm.exceptions.ClientError as exc:
            print(f"Could not delete model {model_name}: {exc}")

    print("\nTeardown complete. Endpoint is gone - no one can invoke it anymore.")
    print("Remaining (pennies/month): S3 bucket, ECR repo and IAM role.")


if __name__ == "__main__":
    main()
