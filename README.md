# MAE vs Expression Supervision (DAPI nucleus encoders)

Brief: `PLAN.md`. Decisions and AI-use log: `LOG.md`.

## Phases (one command each; filled in as phases are built)
0. Environment: `./env_create.sh`
1. URL -> section mapping: `.env/bin/python -I scripts/map_urls.py data/meta/xenium_dataset_download_commands_tier1.txt data/meta/sections.csv data/meta/url_map.csv`
