"""
test_single_heal.py
"""
import asyncio
from playwright.async_api import async_playwright
from playwright_stealth import Stealth

url = "https://www.oddsportal.com/football/h2h/aston-villa-W00wmLO0/salzburg-Olvehxrl/#dtgagL7e"

async def test_scrape():
    stealth = Stealth()
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context()
        page = await context.new_page()
        await stealth.apply_stealth_async(page)
        
        print(f"Navigating to: {url}")
        try:
            resp = await page.goto(url, timeout=30000, wait_until="domcontentloaded")
            print(f"HTTP Status: {resp.status}")
            title = await page.title()
            print(f"Page Title: {title}")
            
            # Check if any odds or captcha appears
            content = await page.content()
            if "verify" in content.lower() or "challenge" in content.lower():
                print("Anti-bot or Cloudflare challenge detected.")
            else:
                print("Page loaded successfully without challenge.")
        except Exception as e:
            print("Navigation error:", e)
        finally:
            await browser.close()

if __name__ == "__main__":
    asyncio.run(test_scrape())
