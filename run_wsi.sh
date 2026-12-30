python run_infer_wsi.py \
--gpu="0" \
--batch-size=25 \
--model="/tia/phd-data/u1904706/githubs/local_projects/resnet34_cerberus" \
--input-dir="/tia/phd-data/u1904706/githubs/local_projects/example_image" \
--output-dir="/tia/phd-data/u1904706/githubs/local_projects/cerberus_output" \
--cache-path="/tmp/dcs-tmp.u1904706/claude-1904706/s/290347789835/scratchpad/cache" \
--logging-dir="/tia/phd-data/u1904706/githubs/local_projects/cerberus_output/logging" \
--wsi-file-ext=".tif" \
--save-thumb
