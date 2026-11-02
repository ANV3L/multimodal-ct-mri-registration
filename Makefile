.__FORCE__.:

.__INITIALIZATION__.: .__FORCE__.
	 python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r configs/requirements.txt

.__FETCH_RESOURCES__.: .__INITIALIZATION__.
	.venv/bin/python src/scripts/fetch_resources.py

fetch: .__FETCH_RESOURCES__.


.__GENERATE_PHANTOMS__.: .__FORCE__.
	.venv/bin/python src/generate_dataset.py

generate_phantoms: .__GENERATE_PHANTOMS__.

init: .__INITIALIZATION__.

.__VIEWER__.: .__FORCE__.
	.venv/bin/streamlit run src/viewer_app.py

view: .__VIEWER__.

.__MAIN__.: .__FORCE__.
	.venv/bin/python src/main.py

main: .__MAIN__.

.__PLOT_REPORT__.: .__FORCE__.
	.venv/bin/python src/plot_report.py

plots: .__PLOT_REPORT__.