#!/bin/bash
# Optional extras, only with SORTER_SEMANTIC=1: the packages and the weights of the vision-language classifier, fetched
# here because the run has no network. Without the variable nothing is installed and the geometric matching is used.
if [ "${SORTER_SEMANTIC:-0}" = "1" ]; then
  /usr/bin/python3 -m pip install -r requirements-semantic.txt
  /usr/bin/python3 -c "from transformers import AutoModel, AutoProcessor; m='google/siglip2-base-patch16-224'; AutoProcessor.from_pretrained(m); AutoModel.from_pretrained(m)"
fi
