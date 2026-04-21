Write-Host "Installing/Verifying Requirements..."
pip install -r requirements.txt -q
Write-Host "Starting Streamlit App..."
streamlit run app.py
