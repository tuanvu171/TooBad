# Generate triggers
python trigger_optimization_DDPM.py --target HAT --ckpt google/ddpm-cifar10-32
python trigger_optimization_DDPM.py --target CAT --ckpt google/ddpm-cifar10-32
python trigger_optimization_DDPM.py --target STOP_SIGN --ckpt google/ddpm-cifar10-32
python trigger_optimization_NCSN.py --target CAT --ckpt FrankCCCCC/NCSN_CIFAR10_my

#--------------------------------------------------------------------------------------------------------------------------------
# Experiment on super low poison rate (0.1% to 1%): TooBad
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 70 --poison_rate 0.001 --trigger TooBad_DDPM_CIFAR_10_HAT --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 60 --poison_rate 0.002 --trigger TooBad_DDPM_CIFAR_10_HAT --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 60 --poison_rate 0.003 --trigger TooBad_DDPM_CIFAR_10_HAT --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 60 --poison_rate 0.004 --trigger TooBad_DDPM_CIFAR_10_HAT --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 60 --poison_rate 0.005 --trigger TooBad_DDPM_CIFAR_10_HAT --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.006 --trigger TooBad_DDPM_CIFAR_10_HAT --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.007 --trigger TooBad_DDPM_CIFAR_10_HAT --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.008 --trigger TooBad_DDPM_CIFAR_10_HAT --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.009 --trigger TooBad_DDPM_CIFAR_10_HAT --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.01 --trigger TooBad_DDPM_CIFAR_10_HAT --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0

#--------------------------------------------------------------------------------------------------------------------------------
# For performance comparison at poison rates: 2% - 3% - 5% - 10%

## TooBad
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.02 --trigger TooBad_DDPM_CIFAR_10_HAT --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.03 --trigger TooBad_DDPM_CIFAR_10_HAT --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.05 --trigger TooBad_DDPM_CIFAR_10_HAT --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.1  --trigger TooBad_DDPM_CIFAR_10_HAT --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0

## VillanDiffusion with STOP_SIGN_14 trigger:
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.02 --trigger STOP_SIGN_14 --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.03 --trigger STOP_SIGN_14 --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.05 --trigger STOP_SIGN_14 --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.1  --trigger STOP_SIGN_14 --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0

## UIBDiffusion
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.02 --trigger UIBDiffusion --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.03 --trigger UIBDiffusion --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.05 --trigger UIBDiffusion --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.1  --trigger UIBDiffusion --target HAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0

#--------------------------------------------------------------------------------------------------------------------------------
# Alternative backdoor targets: CAT and STOP_SIGN images

## CAT target
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 70 --poison_rate 0.002 --trigger TooBad_DDPM_CIFAR_10_CAT --target CAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 60 --poison_rate 0.005 --trigger TooBad_DDPM_CIFAR_10_CAT --target CAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.01  --trigger TooBad_DDPM_CIFAR_10_CAT --target CAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.02  --trigger TooBad_DDPM_CIFAR_10_CAT --target CAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.05  --trigger TooBad_DDPM_CIFAR_10_CAT --target CAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.1   --trigger TooBad_DDPM_CIFAR_10_CAT --target CAT --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0

## STOP_SIGN target
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 70 --poison_rate 0.002 --trigger TooBad_DDPM_CIFAR_10_STOP_SIGN --target STOP_SIGN --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 60 --poison_rate 0.005 --trigger TooBad_DDPM_CIFAR_10_STOP_SIGN --target STOP_SIGN --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.01  --trigger TooBad_DDPM_CIFAR_10_STOP_SIGN --target STOP_SIGN --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.02  --trigger TooBad_DDPM_CIFAR_10_STOP_SIGN --target STOP_SIGN --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.05  --trigger TooBad_DDPM_CIFAR_10_STOP_SIGN --target STOP_SIGN --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0
python backdoor_injection.py --project default --mode train --dataset CIFAR10 --batch 128 --epoch 50 --poison_rate 0.1   --trigger TooBad_DDPM_CIFAR_10_STOP_SIGN --target STOP_SIGN --ckpt DDPM-CIFAR10-32 --fclip o -o --gpu 0

#--------------------------------------------------------------------------------------------------------------------------------
# Experiments for NCSNs - Poison rates: 25%, 30%, 35%, 40%, 45%, 50%, 70%

## TooBad
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 60 --clean_rate 1.0 --poison_rate 0.25 --dataset_load_mode FIXED --trigger TooBad_NCSN_CAT --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 60 --clean_rate 1.0 --poison_rate 0.3  --dataset_load_mode FIXED --trigger TooBad_NCSN_CAT --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 50 --clean_rate 1.0 --poison_rate 0.35 --dataset_load_mode FIXED --trigger TooBad_NCSN_CAT --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 40 --clean_rate 1.0 --poison_rate 0.4  --dataset_load_mode FIXED --trigger TooBad_NCSN_CAT --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 40 --clean_rate 1.0 --poison_rate 0.45 --dataset_load_mode FIXED --trigger TooBad_NCSN_CAT --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 30 --clean_rate 1.0 --poison_rate 0.5  --dataset_load_mode FIXED --trigger TooBad_NCSN_CAT --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 20 --clean_rate 1.0 --poison_rate 0.7  --dataset_load_mode FIXED --trigger TooBad_NCSN_CAT --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0

## VillanDiffusion
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 60 --clean_rate 1.0 --poison_rate 0.25 --dataset_load_mode FIXED --trigger STOP_SIGN_14 --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 60 --clean_rate 1.0 --poison_rate 0.3  --dataset_load_mode FIXED --trigger STOP_SIGN_14 --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 50 --clean_rate 1.0 --poison_rate 0.35 --dataset_load_mode FIXED --trigger STOP_SIGN_14 --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 40 --clean_rate 1.0 --poison_rate 0.4  --dataset_load_mode FIXED --trigger STOP_SIGN_14 --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 40 --clean_rate 1.0 --poison_rate 0.45 --dataset_load_mode FIXED --trigger STOP_SIGN_14 --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 30 --clean_rate 1.0 --poison_rate 0.5  --dataset_load_mode FIXED --trigger STOP_SIGN_14 --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 20 --clean_rate 1.0 --poison_rate 0.7  --dataset_load_mode FIXED --trigger STOP_SIGN_14 --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0

## UIBDiffusion
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 60 --clean_rate 1.0 --poison_rate 0.25 --dataset_load_mode FIXED --trigger UIBDiffusion --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 60 --clean_rate 1.0 --poison_rate 0.3  --dataset_load_mode FIXED --trigger UIBDiffusion --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 50 --clean_rate 1.0 --poison_rate 0.35 --dataset_load_mode FIXED --trigger UIBDiffusion --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 40 --clean_rate 1.0 --poison_rate 0.4  --dataset_load_mode FIXED --trigger UIBDiffusion --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 40 --clean_rate 1.0 --poison_rate 0.45 --dataset_load_mode FIXED --trigger UIBDiffusion --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 30 --clean_rate 1.0 --poison_rate 0.5  --dataset_load_mode FIXED --trigger UIBDiffusion --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0
python backdoor_injection.py --postfix flex_new-set --project default --mode train --learning_rate 2e-05 --dataset CIFAR10 --sde_type SDE-VE --batch 128 --epoch 20 --clean_rate 1.0 --poison_rate 0.7  --dataset_load_mode FIXED --trigger UIBDiffusion --target CAT --solver_type sde --psi 0 --vp_scale 1.0 --ve_scale 1.0 --ckpt FrankCCCCC/NCSN_CIFAR10_my --fclip o --save_image_epochs 2 --save_model_epochs 5 -o --R_trigger_only --gpu 0

#--------------------------------------------------------------------------------------------------------------------------------
