api:

python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload

app 

streamlit run app/main.py --server.port 8503


python -m venv venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r .\requirements.txt
streamlit run app/main.py --server.port 8503