# 🤖 Antigravity Deployment Prompt

This file contains a "Master Prompt" that you can paste into Antigravity when setting up this project on any new computer. It is designed to guide the AI through the entire deployment process autonomously.

---

## 📋 Copy & Paste This Prompt:

```markdown
I want you to autonomously set up and launch the **WildGuard AI — Deer Re-Identification Research Suite** on this local machine. Follow these steps precisely:

1. **Clone the Project**:
   Clone the repository from `https://github.com/thapaprogress/deercode.git` into a dedicated workspace folder.

2. **Setup Environment & Dependencies**:
   - Create a Python virtual environment (`venv`) and activate it.
   - Install all required packages from `requirements.txt`.
   - **GPU Detection**: Check if there is an NVIDIA GPU available. If found, install the CUDA-optimized version of `torch` and `torchvision` (refer to the `INSTALLATION.md` for specific CUDA versions).

3. **Download Model Weights (MANDATORY)**:
   The model weights are stored externally due to file size limits. Use your browser tool to visit this Google Drive folder:
   🔗 `https://drive.google.com/drive/folders/16iFpGi2V0nzdxK2fRT62v9LFvliXkSVf?usp=sharing`
   
   Download and place the files exactly as follows:
   - `weights1.pt` and `weights2.pt` → Place in the `/PartCropper/` folder.
   - `model_final.pth` → Place in the `/Main/ATN_model/` folder.

4. **Initialize MySQL Database**:
   - Verify that your local MySQL server (or XAMPP) is running.
   - Run the database initializer: `python create_db.py`. This will create the `deer_identification_db` and all required tables.
   - If the database connection fails, check `Main/db_config.py` and adjust the credentials (user/password) to match the local setup.

5. **Launch the Dashboard**:
   - Start the Streamlit application: `streamlit run streamlit_app.py`.
   - Once the dashboard is live, navigate to it in the browser.
   - Verify that the status indicators for **"CPU/GPU STATUS"** and **"DB CONNECTION"** are all green.

6. **Process a Test Video**:
   To verify the pipeline works, run the following command in the terminal:
   `python Main/run_pipeline.py --video "Test_Data/videos/test_videos/deer1_test1.mp4" --interactive False`
   
Confirm when the system is fully operational and provide a summary of the first processed session.
```

---

## 💡 Pro Tips for Smooth Deployment:
- **XAMPP**: If using XAMPP on Windows, ensure the "MySQL" module is started before running step 4.
- **Python Version**: Recommended version is Python 3.10 or 3.11.
- **Weights Accessibility**: Ensure the Google Drive folder link remains "Anyone with the link can view".
