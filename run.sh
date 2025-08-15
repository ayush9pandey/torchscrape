#!/bin/bash

# This is a simple script to run the bioscrape inference.
# On an HPC cluster, you would typically use a job scheduler like SLURM.
# Here is an example of what a SLURM script might look like:

# #!/bin/bash
# #SBATCH --job-name=bioscrape_inference
# #SBATCH --output=logs/slurm-%j.out
# #SBATCH --error=logs/slurm-%j.err
# #SBATCH --nodes=1
# #SBATCH --ntasks-per-node=1
# #SBATCH --cpus-per-task=4  # Adjust based on the number of cores you want to use
# #SBATCH --time=1:00:00     # Adjust based on expected runtime

# # Load any necessary modules (e.g., python)
# # module load python/3.8

# # Activate your python environment if you have one
# # source /path/to/your/venv/bin/activate

# # Run the python script
# python bayesian_inference_benchmarks/parallel_bioscrape_inference.py

echo "Running bioscrape inference..."
python bayesian_inference_benchmarks/parallel_bioscrape_inference.py > logs/inference_stdout.log 2> logs/inference_stderr.log
echo "Inference complete."
