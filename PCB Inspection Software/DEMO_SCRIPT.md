# Presentation 2 demonstration

Before the presentation, start the laptop app with **Start PCB Demo.cmd** and open http://127.0.0.1:5000. In another tab, import **PCB Inspector - Velxio.zip** and run it with **Camera** off. Rehearse once and restart the Velxio simulation so its saved results begin with B009_J2.

1. **Introduce the block diagram.** “We are demonstrating the ESP32-CAM control sequence in Velxio and running our inspection model on synthetic PCB images on the laptop.”
2. **Press SCAN in Velxio.** Point to the two relays for white and UV and the transistor switch for near-IR. Each stage lasts 1.4 seconds. Show the OLED and the single pass beep for the first saved result. Press again if you want to demonstrate the two-beep fail signal.
3. **Switch to the laptop app.** Select **B009_J2** and press **SCAN** for a passing sample. Then scan **B009_J3** for a solder bridge. **B009_J1** is an optional cold-joint example. Point to the three images, the predicted class, and the overall verdict. The model runs live on the laptop using those saved images.
4. **Open Database.** Show that each new scan has a record in SQLite. Point to the joint ID, predicted class, and verdict. The three images belong to the same joint.
5. **Close with the next milestone.** “We’ll assemble the rig, collect labelled images from real boards, and measure inspection accuracy and runtime on the ESP32-CAM.”

If you show the model comparison chart, describe its reported 95% as accuracy on held-out **synthetic** samples. The generator includes appearance differences by class. The simulation shows the control sequence and replays results from the laptop model. The on-screen compute time measures laptop inference and processing.
