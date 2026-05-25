"""
Patch notebook to save chart images, then execute it with nbconvert.
"""
import json
import os

nb_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thesis_chatbot.ipynb")

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Ensure outputs dir creation is in the notebook early on
# Find the config cell (the one with load_dotenv) and add output dir creation
for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        src = "".join(cell["source"])
        if "load_dotenv()" in src and "output_dir" not in src:
            cell["source"].extend([
                "\n",
                "\n",
                "# create outputs folder for saving charts\n",
                "output_dir = \"./outputs\"\n",
                "if not os.path.exists(output_dir):\n",
                "    os.makedirs(output_dir)\n",
                "print(\"Output directory: \" + output_dir)\n",
            ])
            break

# Patch chart cells to add savefig before plt.show()
chart_patches = {
    "Intent Classfication Accuracy - 5 Model Comparision": (
        "plt.show()",
        'plt.savefig(os.path.join(output_dir, "accuracy_comparison.png"), dpi=150, bbox_inches="tight")\nprint("Saved accuracy_comparison.png")\nplt.show()'
    ),
    "RAG vs AI-Only Response Evalution": (
        "plt.show()",
        'plt.savefig(os.path.join(output_dir, "rag_evaluation.png"), dpi=150, bbox_inches="tight")\nprint("Saved rag_evaluation.png")\nplt.show()'
    ),
    "LSTM Trayning Curve": (
        "plt.show()",
        'plt.savefig(os.path.join(output_dir, "lstm_training.png"), dpi=150, bbox_inches="tight")\nprint("Saved lstm_training.png")\nplt.show()'
    ),
}

patched = 0
for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        src = "".join(cell["source"])
        for chart_id, (old, new) in chart_patches.items():
            if chart_id in src and old in src:
                new_src = src.replace(old, new)
                cell["source"] = [new_src]
                patched += 1
                print(f"Patched chart: {chart_id}")

print(f"Total charts patched: {patched}")

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Notebook patched and saved.")
