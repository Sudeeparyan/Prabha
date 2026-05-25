"""
Execute the thesis notebook and save all outputs inline.
Uses nbconvert ExecutePreprocessor programmatically.
"""
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
import os

nb_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thesis_chatbot.ipynb")

print("Loading notebook...")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = nbformat.read(f, as_version=4)

print("Executing notebook (this will take several minutes)...")
print("  - ML model training")
print("  - LSTM training (20 epochs)")
print("  - GRU training (20 epochs)")
print("  - Gemini API evaluation (12 calls with delays)")
print("  - Chart generation")
print("")

ep = ExecutePreprocessor(
    timeout=900,
    kernel_name="python3",
)

try:
    ep.preprocess(nb, {"metadata": {"path": os.path.dirname(os.path.abspath(__file__))}})
    print("")
    print("Notebook executed successfully!")
except Exception as e:
    print(f"Error during execution: {e}")
    print("Saving partial results...")

# Save the executed notebook with all outputs
print("Saving notebook with outputs...")
with open(nb_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print("Done! Notebook saved with all outputs.")
print("")

# Check if output images were created
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
if os.path.exists(output_dir):
    files = os.listdir(output_dir)
    print(f"Output files in ./outputs/:")
    for fname in sorted(files):
        fpath = os.path.join(output_dir, fname)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"  {fname} ({size_kb:.1f} KB)")
else:
    print("No outputs directory found")
