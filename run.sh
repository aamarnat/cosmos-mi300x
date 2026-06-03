#!/bin/bash
docker run --rm -it \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  -v /path/to/weights:/workspace/weights \
  -v hf_cache:/workspace/hf_cache \
  cosmos-predict2.5
