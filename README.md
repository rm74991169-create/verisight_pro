# VeriSight Pro (core build)
Windows PowerShell, Python 3.10-3.12:

    py -3.11 -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn app.main:app

Open http://127.0.0.1:8000. The first start downloads the models.
GPU: install the CUDA build of torch from pytorch.org.

Scores are screening signals, not proof. Calibrate thresholds on your own labelled data.
ELA and FFT maps are visual aids and do not affect the score.
Set VERISIGHT_KEY to a private secret so report signatures are meaningful.
