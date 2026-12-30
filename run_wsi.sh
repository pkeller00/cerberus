python run_infer_wsi.py \
--gpu="0" \
--batch_size=25 \
--model="/tia/phd-data/u1904706/githubs/local_projects/resnet34_cerberus" \
--input_dir="/tia/phd-data/u1904706/githubs/local_projects/example_image" \
--output_dir="/tia/phd-data/u1904706/githubs/local_projects/cerberus_output" \
--cache_path="/tmp/dcs-tmp.u1904706/claude-1904706/s/290347789835/scratchpad/cache" \
--logging_dir="/tia/phd-data/u1904706/githubs/local_projects/cerberus_output/logging" \
--wsi_file_ext=".tif" \
--save_thumb
