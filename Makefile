.__FORCE__.:

.__INITIALIZATION__.: .__FORCE__.
	 python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r configs/requirements.txt

fetch: .__INITIALIZATION__.
	.venv/bin/python src/scripts/fetch_resources.py