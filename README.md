DATASET DOWNLOAD & MANAGEMENT UTILITY



This project contains Python scripts designed to download, inspect, and extract datasets from sources like Figshare and AWS S3 (supporting partial byte-range downloads and remote ZIP file manipulation).



PREREQUISITES

- Python 3.8 or higher installed on your system.

- Visual Studio Code or any preferred terminal interface.



PROJECT SETUP & INSTALLATION GUIDE (WINDOWS)



1. Open your project folder in your terminal or Visual Studio Code.



2. Create a Python Virtual Environment (.venv):

   Run the following command in your terminal to create a local virtual environment:

   python -m venv .venv



3. Activate the Virtual Environment:

   - If using PowerShell:

     .\.venv\Scripts\Activate.ps1

     (Note: If you encounter an execution policy restriction, run: Set-ExecutionPolicy Unrestricted -Scope Process)

   - If using Command Prompt (CMD):

     .venv\Scripts\activate.bat



4. Install Required Dependencies:

   With your virtual environment active, install all required third-party libraries:

   pip install -r requirements.txt



RUNNING THE SCRIPTS



- To run your downloader script:

  python download.py



GIT CONFIGURATION (.gitignore)

Make sure your '.gitignore' file includes the following lines to keep your local environment and large downloads out of version control:

- .venv/

- __pycache__/

- downloaded_data/

- my_dataset/

- figshare_dataset/

- *.zip