# This script regenerates all outputs for testing

import subprocess

print("Running main similarity script...")
subprocess.run(["python", "sim_federated.py"])
print("Done. Check results/ folder.")