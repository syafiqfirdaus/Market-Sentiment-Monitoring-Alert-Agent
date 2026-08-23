# Kaggle deployment

This directory is a complete Kaggle Kernel package. It clones the public
repository, runs portfolio optimization and a multi-asset strategy, and saves
CSV outputs under `/kaggle/working/output`.

1. Install and authenticate the Kaggle CLI.
2. From the repository root, run:

   ```bash
   kaggle kernels push -p deployment/kaggle
   ```

3. Open the returned Kaggle URL and inspect the run output.

Internet access is enabled in `kernel-metadata.json` because the example fetches
source code from GitHub and market data from Yahoo Finance. Change `is_private`
to `false` when the notebook is ready to publish.
