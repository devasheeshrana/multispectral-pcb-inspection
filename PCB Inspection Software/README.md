# PCB inspection software

## Run on this laptop

1. Double-click **Start PCB Demo.cmd** and keep the terminal open.
2. Open http://127.0.0.1:5000 in a browser. The existing SQLite data and trained INT8 model load automatically.
3. Open **DEMO_SCRIPT.md** for the Presentation 2 walkthrough. Import **Velxio ESP32-CAM/PCB Inspector - Velxio.zip** in Velxio to show the circuit. Leave **Camera** off.

## Files and folders

| File or folder | Purpose |
|---|---|
| Start PCB Demo.cmd | Starts the local web app using the configured Python environment. |
| app.py | Loads the INT8 model, serves sample images, runs scans, and saves results to SQLite. |
| common.py | Shared image preprocessing, band stacking, and UV flux estimation. |
| static/page.html | Browser interface for the scan sequence, model results, and history. |
| data/images/test | Bundled synthetic white, UV, and near-IR images used during the live demo. |
| data/pcb_inspection.db | Board and joint labels, image paths, and inspection history. |
| model/pcb_cnn_int8.tflite | Trained model used by the laptop app. |
| model/metrics.json and model/results.png | Saved metrics and plots from the synthetic test set. |
| make_dataset.py | Builds the synthetic dataset and database for a future training run. |
| train.py | Trains the baselines, evaluates them, and exports an INT8 model. |
| colab/PCB_Inspection_Simulation.ipynb | Optional Colab workflow for generation, training, and evaluation. Upload a ZIP of the software folder. See the Colab instructions below. |
| requirements.txt | Python packages for setting up the app in another environment. |
| Velxio ESP32-CAM | Import ZIP, matching editable sketch and wiring, library list, sample model outputs, and run guide. |

The supplied data contains the test images used by the demo. To retrain, make a working copy first and regenerate the training and validation images there. Running the generator and training scripts in the live demo folder can replace its database or model outputs.

## Colab archive

From the repository root, create the notebook upload with:

```powershell
git archive --format=zip --prefix=pcb_demo/ --output=pcb_demo.zip 'HEAD:PCB Inspection Software'
```

Upload the resulting **pcb_demo.zip** when the notebook prompts for it.
