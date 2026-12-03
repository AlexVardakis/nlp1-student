#!/bin/bash
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=50G
#SBATCH --time=00:25:00
#SBATCH --job-name=task1_smoke
#SBATCH --output=slurm_smoke_%A.out

module purge
module load 2025
module load Anaconda3/2025.06-1

export HF_HOME="/scratch-shared/$USER/hf_cache"
mkdir -p "$HF_HOME"

cd "$HOME/nlp1-student/part3"
source activate nlp3

python -c '
import json, textwrap
nb = json.load(open("task1_smoke_test.ipynb"))
header = (
    "import builtins, matplotlib, pandas as pd\n"
    "matplotlib.use(\"Agg\")\n"
    "builtins.display = print\n"
    "pd.set_option(\"display.max_columns\", None)\n"
    "pd.set_option(\"display.width\", 200)\n\n"
)
code = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
code = code.replace("plt.show()", "plt.savefig(\"val_wordcount_dist.png\", dpi=150)")
body = "if __name__ == \"__main__\":\n" + textwrap.indent(code, "    ") + "\n"
open("task1_smoke_test.py", "w").write(header + body)
'

python -u task1_smoke_test.py
