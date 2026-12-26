#!/bin/bash
set -e

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Cho phep ghi de duong dan du lieu tu bien moi truong (dat truoc khi goi script nay)
# vi du trong notebook Kaggle: export DATA_PATH=... ; export IMAGE_FOLDER=...
DATA_PATH="${DATA_PATH:-/kaggle/input/datasets/tranthingocbich/vi-llava-data-2k/vi_llava_data/data.json}"
IMAGE_FOLDER="${IMAGE_FOLDER:-/kaggle/input/datasets/tranthingocbich/vi-llava-data-2k/vi_llava_data}"

CUDA_VISIBLE_DEVICES=0 python llava/train/train_mem.py \
    --lora_enable True --lora_r 64 --lora_alpha 128 --mm_projector_lr 2e-5 \
    --bits 4 \
    --model_name_or_path liuhaotian/llava-v1.5-7b \
    --version v1 \
    --data_path "$DATA_PATH" \
    --image_folder "$IMAGE_FOLDER" \
    --vision_tower openai/clip-vit-large-patch14-336 \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --fp16 True \
    --output_dir /kaggle/working/checkpoints/llava-v1.5-7b-vi-task-lora \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 200 \
    --save_total_limit 1 \
    --learning_rate 2e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --model_max_length 1536 \
    --gradient_checkpointing True \
    --dataloader_num_workers 2 \
    --lazy_preprocess True \
    --report_to none
