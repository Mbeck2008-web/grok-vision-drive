# rv_diffuse pretrained weights: pins, licenses, sources

Weights are **never committed**. They are fetched by `scripts/rv_diffuse_fetch_weights.py` (disk guard: aborts if free space after the
download would be < 3 GiB; hash/size mismatch refused; offline run prints SKIP and exits 0) into a cache outside the repo
(`$GVD_RV_DIFFUSE_WEIGHTS`, default `/workspace/gvd-data/rv_diffuse/weights`). Every source is pinned to an exact 40-char HF commit and every
file to a size + sha256 in `gvd/rv_diffuse/checkpoints.json`. Only few-step distilled bases are listed (SDXS / LCM-LoRA / ADD).
fp16/safetensors files only; no EMA, no .ckpt duplicates, no other variants.

| checkpoint | role | repo @ revision | license | license / source URL | files, bytes |
|---|---|---|---|---|---|
| sdxs-512-dreamshaper | default (Historian pick 2026-12-15) | IDKiro/sdxs-512-dreamshaper @ 76f720262bb051da75666b22c902a78c8e16c763 | openrail++ | https://huggingface.co/IDKiro/sdxs-512-dreamshaper/blob/76f720262bb051da75666b22c902a78c8e16c763/README.md ; https://huggingface.co/IDKiro/sdxs-512-dreamshaper/tree/76f720262bb051da75666b22c902a78c8e16c763 | 13, 1.77 GB |
| sd15-inpaint-lcm | fallback (Historian): LCM-LoRA on SD1.5-inpainting, 4 steps; 9-ch inpaint UNet takes [z, mask, masked z] | stable-diffusion-v1-5/stable-diffusion-inpainting @ 8a4288a76071f7280aedbdb3253bdb9e9d5d84bb | creativeml-openrail-m | https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting/blob/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb/README.md ; https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting/tree/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb | 13, 2.13 GB |
| sd15-inpaint-lcm | fallback (Historian): LCM-LoRA on SD1.5-inpainting, 4 steps; 9-ch inpaint UNet takes [z, mask, masked z] | latent-consistency/lcm-lora-sdv1-5 @ cf2fced511dbe7e26c8d1d397e728fbab875db4b | openrail++ | https://huggingface.co/latent-consistency/lcm-lora-sdv1-5/blob/cf2fced511dbe7e26c8d1d397e728fbab875db4b/README.md ; https://huggingface.co/latent-consistency/lcm-lora-sdv1-5/tree/cf2fced511dbe7e26c8d1d397e728fbab875db4b | 2, 0.13 GB |
| sd-turbo | optional reference only, NOT default | stabilityai/sd-turbo @ b261bac6fd2cf515557d5d0707481eafa0485ec2 | Stability AI Community License Agreement (2024-07-05) | https://huggingface.co/stabilityai/sd-turbo/blob/b261bac6fd2cf515557d5d0707481eafa0485ec2/LICENSE.md ; https://huggingface.co/stabilityai/sd-turbo/tree/b261bac6fd2cf515557d5d0707481eafa0485ec2 | 13, 2.58 GB |

## License notes (not legal advice; ship decision for an MIT repo is Michael's)
- IDKiro/sdxs-512-dreamshaper: CreativeML Open RAIL++-M (use-based restrictions; not MIT). Card front matter; teacher dreamshaper-8-lcm creativeml-openrail-m, TAESD MIT (per Historian).
- stabilityai/sd-turbo: NON-COMMERCIAL / revenue-capped (free < US$1M revenue, else Enterprise). Not MIT-compatible; reference only.
- sd-turbo: flagged non-commercial / revenue-capped (Stability Community License): reference only, not the default.

Pick rationale and the candidate table: /workspace/shared-cache/rv-diffusion.md (section "Historian — research + baseline"). Measured zero-shot numbers: /workspace/shared-cache/handoffs/rv_diff_weights_<sha>.md.
