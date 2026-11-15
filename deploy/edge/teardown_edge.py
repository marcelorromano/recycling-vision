"""Tear down the public edge: CloudFront, S3, API Gateway, Lambda and IAM role.

Order matters, and this script encodes it:
    1. CloudFront must be DISABLED and propagated before it can be deleted
       (that is the slow part - usually 5-15 minutes)
    2. the Origin Access Control can only go once no distribution uses it
    3. the Lambda must go before its IAM role
    4. the S3 bucket must be emptied before it can be deleted

Usage:
    python deploy/edge/teardown_edge.py --profile recycling
    python deploy/edge/teardown_edge.py --profile recycling --skip-cloudfront-wait
"""

import argparse
import time

import boto3

LAMBDA_NAME = "recycling-vision-detect"
ROLE_NAME = "recycling-vision-lambda-role"
ROLE_POLICY_NAME = "invoke-sagemaker-endpoint"
API_NAME = "recycling-vision-api"
BUCKET_PREFIX = "recycling-vision-site"
OAC_NAME = "recycling-vision-oac"
DISTRIBUTION_COMMENT = "recycling-vision static site"


def find_distributions(cf) -> list:
    return [
        d
        for d in cf.list_distributions().get("DistributionList", {}).get("Items", [])
        if d.get("Comment") == DISTRIBUTION_COMMENT
    ]


def disable_and_delete_distributions(cf, wait_seconds: int = 900) -> None:
    """CloudFront refuses to delete an enabled distribution."""
    distributions = find_distributions(cf)
    if not distributions:
        print("   no CloudFront distribution found")
        return

    for summary in distributions:
        dist_id = summary["Id"]
        for attempt in range(1, 4):
            current = cf.get_distribution(Id=dist_id)
            config, etag = current["Distribution"]["DistributionConfig"], current["ETag"]
            status = current["Distribution"]["Status"]

            if not config["Enabled"] and status == "Deployed":
                break
            if config["Enabled"]:
                config["Enabled"] = False
                cf.update_distribution(DistributionConfig=config, Id=dist_id, IfMatch=etag)
                print(f"   distribution {dist_id} disabled, waiting for propagation...")
            else:
                print(f"   distribution {dist_id} still {status}, waiting...")

            deadline = time.time() + wait_seconds
            while time.time() < deadline:
                if cf.get_distribution(Id=dist_id)["Distribution"]["Status"] == "Deployed":
                    break
                time.sleep(30)

        etag = cf.get_distribution(Id=dist_id)["ETag"]
        cf.delete_distribution(Id=dist_id, IfMatch=etag)
        print(f"   distribution deleted: {dist_id}")


def delete_oac(cf) -> None:
    for item in cf.list_origin_access_controls()["OriginAccessControlList"].get("Items", []):
        if item["Name"] == OAC_NAME:
            cf.delete_origin_access_control(Id=item["Id"], IfMatch=item["ETag"])
            print(f"   OAC deleted: {OAC_NAME}")
            return
    print("   no OAC found")


def delete_lambda(lam) -> None:
    try:
        lam.delete_function(FunctionName=LAMBDA_NAME)
        print(f"   Lambda deleted: {LAMBDA_NAME}")
    except lam.exceptions.ResourceNotFoundException:
        print("   no Lambda found")


def delete_api(apigw) -> None:
    api = next((a for a in apigw.get_apis()["Items"] if a["Name"] == API_NAME), None)
    if api is None:
        print("   no HTTP API found")
        return
    apigw.delete_api(ApiId=api["ApiId"])
    print(f"   HTTP API deleted: {api['ApiId']}")


def empty_and_delete_bucket(s3, bucket: str) -> None:
    try:
        s3.head_bucket(Bucket=bucket)
    except s3.exceptions.ClientError:
        print("   no site bucket found")
        return

    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket)
    deleted = 0
    for page in pages:
        for obj in page.get("Contents", []):
            s3.delete_object(Bucket=bucket, Key=obj["Key"])
            deleted += 1
    s3.delete_bucket(Bucket=bucket)
    print(f"   bucket emptied ({deleted} objects) and deleted: {bucket}")


def delete_role(iam) -> None:
    try:
        iam.delete_role_policy(RoleName=ROLE_NAME, PolicyName=ROLE_POLICY_NAME)
    except iam.exceptions.NoSuchEntityException:
        pass
    try:
        iam.delete_role(RoleName=ROLE_NAME)
        print(f"   IAM role deleted: {ROLE_NAME}")
    except iam.exceptions.NoSuchEntityException:
        print("   no IAM role found")


def main() -> None:
    parser = argparse.ArgumentParser(description="Delete the public edge resources")
    parser.add_argument("--profile", default=None, help="AWS CLI profile (SSO: 'recycling')")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument(
        "--skip-cloudfront-wait",
        action="store_true",
        help="only disable CloudFront and stop (delete it later)",
    )
    args = parser.parse_args()

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    account_id = session.client("sts").get_caller_identity()["Account"]
    cf = session.client("cloudfront")
    lam = session.client("lambda")
    apigw = session.client("apigatewayv2")
    s3 = session.client("s3")
    iam = session.client("iam")

    bucket = f"{BUCKET_PREFIX}-{account_id}"

    print("1/6 CloudFront distribution (disable + delete, this is the slow one)...")
    disable_and_delete_distributions(cf)

    print("2/6 Origin Access Control...")
    delete_oac(cf)

    print("3/6 Lambda function...")
    delete_lambda(lam)

    print("4/6 API Gateway HTTP API...")
    delete_api(apigw)

    print("5/6 S3 site bucket...")
    empty_and_delete_bucket(s3, bucket)

    print("6/6 IAM role...")
    delete_role(iam)

    print()
    print("Edge teardown complete. The SageMaker endpoint is untouched:")
    print("  python deploy/sagemaker/teardown.py --profile recycling")


if __name__ == "__main__":
    main()
