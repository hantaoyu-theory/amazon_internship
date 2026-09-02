#!/bin/bash
# Pull whatever the helper instances dropped in the shared S3 inbox/ -> local inbox/.
# Instance 1 (primary) runs this, inspects the files, then promotes validated ones into results/.
# Helpers upload to: s3://.../opsd_autoformal/inbox/<inst>/<file>  (see inbox/README.md)
set -u
B=socrates-ml-pillar; R=eu-south-1; PRE=hantaoyu/opsd_autoformal
cd /home/ubuntu/hantaoyu/opsd_autoformal
mkdir -p inbox
echo "[pull-inbox] s3://$B/$PRE/inbox/ -> ./inbox/"
aws s3 sync "s3://$B/$PRE/inbox" inbox --region $R | tail -20
echo "[pull-inbox] contents:"
find inbox -type f ! -name README.md | sort
