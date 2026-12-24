# DriftSense demo video: script (P11.3)

Optional, for a video kept on your own laptop (not published). The same order also works as
a live walkthrough in an interview.

Target length: about 3½ minutes. Record the **live local version**, not the Hugging Face demo:
it runs the real model, so typing your own lines works on camera.

Speak slowly. It is fine to pause, and to record a scene again.

## Before you record

1. Close other windows and turn on Do Not Disturb (Windows: click the bell at the bottom
   right, then **Do not disturb**).
2. Start the app. In the `driftsense` folder:
   - `cd frontend`, then `npm run build`, then `cd ..`
   - `uv run uvicorn driftsense.serve.app:app --port 8000`
3. Open **http://localhost:8000** in Edge. Press **F11** for full screen. Zoom to 110% if the
   text looks small (**Ctrl** and **+**).
4. Practise the whole run once without recording.

## Scenes 1 and 2: what it is, and the problem (0:00 – 0:45). Page: **Model**

Before recording, click **Model** in the top menu (the app opens on Live monitor).

> "Hi, I'm Nanditha. This is DriftSense, a log anomaly detector I built that keeps working
> when software updates change the wording of log messages. It runs on a laptop CPU, and
> everything you'll see is the real model."

Point at **Known message types** (44) and **Real log sessions ready to replay**.

> "Most detectors turn each log message into an ID number. When a developer rewords a
> message, the detector sees an unknown ID and breaks, even though nothing is wrong.
> DriftSense reads what each message *means*, using a small language model, and a
> Transformer scores the whole session."

## Scene 3: live monitor (0:45 – 1:35). Page: **Live monitor**

1. Choose **10 min per second**, then click **Start replay**.
2. > "This replays five minutes of real Hadoop logs that the model never saw in training:
   > about three thousand blocks. Each dot is one block's score; above the line is an alert."
3. When alerts appear on the right, click one.
4. > "For each alert, it shows which lines caused it. Here it's this error line."
5. Wait for the end.
   > "All 147 real failures were caught, with zero false alarms at the end."

## Scene 4: try it yourself (1:35 – 2:25). Page: **Score logs**

1. Click **Load a normal session**, then the **Score 13 lines** button.
   > "A normal session: low score, no alert."
2. Click **Load it with a write error added**, then **Score**.
   > "Add one write-error line, and the score rises, but it stays below the alert line. One added
   > line is not enough for this model; the real failures you just saw were."
3. Click **Load a normal session** again. In the box, change the words **Receiving block**
   to **Getting block** in the first three lines. Click **Score**.
   > "Now I'll pretend a software update reworded a message. The model has never seen
   > 'Getting block', and it shows three new message types, but the score barely moves:
   > still normal. An ID-based detector would break here."

(Tested with the served model, seed 6: the score moves from −9.31 to −9.33, with no alert. The write
error gives −6.06, with an alert line of −1.59.)

## Scene 5: the benchmark (2:25 – 3:00). Page: **Drift lab**

1. Choose **Reworded**.
   > "I measured this on purpose. With 20% of lines reworded, version 1.0 stays at F1 0.97 and 1.1 at 0.89 on average,
   > while LightGBM and DeepLog fall below 0.06."
2. Choose **New message**.
   > "I'm honest about the weak spot: a brand-new extra message hurts it. A drift monitor
   > catches that, and recalibration without labels recovers 75% of the loss."

## Scene 6: results and close (3:00 – 3:35). Page: **Benchmarks**

> "On unchanged logs, a simple LightGBM model is actually slightly better, and I report
> that. DriftSense's strength is robustness. It scores a session in under 3 milliseconds on
> a CPU."

Optional: click **Model** again. **Learned while running** now shows the new message types
from Scene 4.

> "It even learned the reworded messages while running, with no retraining. The code, an
> report and a live demo are linked on GitHub. Thanks for watching."

## Recording (free, built into Windows 11)

1. Press **Windows + Shift + R**. The Snipping Tool opens in screen-recording mode.
2. Drag a box around the whole screen.
3. Turn the **microphone** icon on.
4. Click **Start**. Wait for the 3-second countdown.
5. When you finish, click the red **Stop** button.
6. The video opens. Click **Save** and save it as `DriftSense_demo.mp4`, **outside** the
   project folder (for example, in Videos), because videos are too big for git.

To cut out mistakes, open the video in **Clipchamp** (free, in the Start menu) and trim it.

## Keeping it

The video is not published (decided 2026-12-20). Keep it on your laptop. It is handy for
interviews: you can play it if a live demo is not possible.
