import os
from dotenv import load_dotenv

# Tìm tệp .env ở thư mục gốc của dự án
# (Giả sử settings.py nằm trong config/, .env nằm ở gốc)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(BASE_DIR, '.env')

# Tải các biến từ tệp .env
load_dotenv(dotenv_path=ENV_PATH)

# Đọc các biến từ môi trường
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")