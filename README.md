
# Challenge 22 WhatsApp Analyzer — v2

**What’s new**
- More robust date parsing (`d.m.yy` / `d.m.yyyy` and `/` too).
- Expanded Hebrew system events (name change, "now the group is under your management", pinned by, security code, etc.).
- **Hourly avg/day is now *correct***: includes zero-message hours in the average, so patterns aren’t biased.
- Toggle to **include system events** in counts/graphs.
- "People left" now shows **events** and **distinct people**.
- Cleaner Streamlit UI with tabs and compact charts.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
