"""
Capture screenshots of the Gradio app interface using Selenium.
Saves images to docs/screenshots/
"""
import os
import time
from pathlib import Path

try:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.chrome.service import Service
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    SELENIUM_OK = True
except ImportError:
    SELENIUM_OK = False

OUT_DIR = Path(__file__).parent / "docs" / "screenshots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

URL = "http://127.0.0.1:7860"

def make_driver():
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1400,900")
    opts.add_argument("--hide-scrollbars")
    opts.add_argument("--force-device-scale-factor=1.5")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    return webdriver.Chrome(options=opts)

def scroll_and_shot(driver, filename, scroll_y=0, extra_wait=0):
    driver.execute_script(f"window.scrollTo(0, {scroll_y});")
    time.sleep(0.6 + extra_wait)
    path = str(OUT_DIR / filename)
    driver.save_screenshot(path)
    print(f"  saved → {path}")

def run():
    driver = make_driver()
    try:
        print("Opening app…")
        driver.get(URL)
        # wait for Gradio to fully render
        WebDriverWait(driver, 20).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, ".gradio-container"))
        )
        time.sleep(3)   # let fonts / theme settle

        # 1. Full hero / top section
        driver.set_window_size(1400, 900)
        scroll_and_shot(driver, "01_hero.png", scroll_y=0, extra_wait=0.5)

        # 2. Model selector + upload area
        scroll_and_shot(driver, "02_model_selector.png", scroll_y=250)

        # 3. Input / Output image panels
        scroll_and_shot(driver, "03_image_panels.png", scroll_y=500)

        # 4. Restore button + metrics panel (scroll further)
        scroll_and_shot(driver, "04_metrics_panel.png", scroll_y=900)

        # 5. Charts row
        scroll_and_shot(driver, "05_charts.png", scroll_y=1300)

        # 6. Full-page tall screenshot (1400 × 3000)
        driver.set_window_size(1400, 3000)
        time.sleep(1)
        scroll_and_shot(driver, "06_full_page.png", scroll_y=0, extra_wait=1)

        # 7. Model guide accordion — open it first
        driver.set_window_size(1400, 900)
        time.sleep(0.5)
        driver.execute_script("window.scrollTo(0, 0);")
        time.sleep(0.4)
        try:
            accordion = driver.find_element(By.XPATH, "//button[contains(.,'Model Selection Guide')]")
            accordion.click()
            time.sleep(1.5)
            scroll_and_shot(driver, "07_model_guide.png", scroll_y=200)
        except Exception as e:
            print(f"  (accordion not found: {e})")

        print("\nAll screenshots saved to docs/screenshots/")
    finally:
        driver.quit()

if __name__ == "__main__":
    if not SELENIUM_OK:
        print("selenium not installed. Installing…")
        os.system("pip install selenium")
        print("Please re-run this script.")
    else:
        run()
