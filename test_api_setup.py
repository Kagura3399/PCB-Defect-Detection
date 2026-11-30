
import os
from pathlib import Path
from dotenv import load_dotenv

# 讀取專案根目錄的 .env
project_dir = Path(__file__).resolve().parent
env_path = project_dir / ".env"

if not env_path.exists():
    print("錯誤：找不到 .env 檔案")
    raise SystemExit(1)

load_dotenv(env_path)

api_key = os.getenv("OPENAI_API_KEY", "").strip()

if api_key.startswith("sk-") and len(api_key) > 20:
    print("API Key 已成功讀取！")
    print("環境變數設定正常，可以準備串接 GPT API。")
else:
    print("API Key 未設定或格式不正確，請檢查 .env")
