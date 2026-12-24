# Multispectral PCB Solder and Flux Inspection

This engineering project explores how visible, UV and near-infrared images can help inspect solder joints and flux residue. The current work consists of a laptop inspection app that runs an INT8 model on synthetic samples and a Velxio simulation of the proposed ESP32-CAM control circuit.

## Demo screenshots

### Velxio circuit simulation

The simulated ESP32-CAM sequences the white and UV relay channels and the transistor-switched near-IR channel. The OLED displays a saved inspection result.

![Velxio canvas showing the ESP32-CAM, scan button, OLED, buzzer and three light-switching stages](Design%20and%20Demo%20Images/velxio%20simulation.png)

### Tri-spectral laptop demo

The laptop app displays three synthetic views of the same solder joint under white, UV and near-infrared illumination.

![Laptop inspection app showing side-by-side white, UV and near-infrared images of a synthetic PCB joint](Design%20and%20Demo%20Images/test%20sample.png)

## Run the laptop demo

From the repository root, create a Python 3.12 environment and install the dependencies.

```powershell
py -3.12 -m venv .pcb-demo-env
& ./.pcb-demo-env/Scripts/python.exe -m pip install -r "PCB Inspection Software/requirements.txt"
& ./.pcb-demo-env/Scripts/python.exe "PCB Inspection Software/app.py"
```

Open [the local app](http://127.0.0.1:5000), select a joint and press **SCAN**. Try `B009_J2` for a passing joint and `B009_J3` for a bridge. The app displays the three synthetic images, runs the saved model and writes the result to the SQLite scan history.

## Run the Velxio simulation

Open the [presentation layout](PCB%20Inspection%20Software/Velxio%20ESP32-CAM/PCB%20Inspector%20-%20Presentation%20Layout.vlx) in the [Velxio editor](https://velxio.dev/editor/), leave **Camera** off and press **SCAN**. The simulated ESP32-CAM sequences the white and UV relay channels and the transistor-switched near-IR channel. The OLED and buzzer report a saved laptop result. To replay a result for a different joint, scan it in the laptop app and use its **Download Velxio project** link.

## Project files

| Location | Contents |
| --- | --- |
| [PCB Inspection Software](PCB%20Inspection%20Software/) | Flask app, image preparation, dataset generator, training code and simulation files |
| [Model](PCB%20Inspection%20Software/model/) | Trained INT8 TFLite model, saved metrics and results plot |
| [Data](PCB%20Inspection%20Software/data/) | SQLite database and 300 synthetic test images from 100 joints |
| [Design and Demo Images](Design%20and%20Demo%20Images/) | Velxio circuit and tri-spectral demo screenshots |

The [demo walkthrough](PCB%20Inspection%20Software/DEMO_SCRIPT.md) covers the presentation sequence. The [software guide](PCB%20Inspection%20Software/README.md) describes the code and data files.

## Evaluation status

The saved tri-band INT8 model scored 95% on 100 held-out synthetic joints. That result characterizes the generated dataset. Physical assembly, real-board image collection, validation on real joints and deployment measurements on the ESP32-CAM are future work.

The repository includes the images used by the demo. To retrain, regenerate the synthetic training and validation data in a working copy before running the training script.
