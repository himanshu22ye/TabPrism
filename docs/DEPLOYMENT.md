# Deploy from GitHub

```mermaid
flowchart LR
    Repo[GitHub main] --> CI[GitHub Actions]
    Repo --> UI[React and Vite on Vercel]
    Repo -->|Manual Docker deploy| API[FastAPI on Render]
    UI -->|CSV and settings| API
    API -->|Ranked estimates| UI
    API --> Model[selector.json]
```

The [live API documentation](https://tabprism-api.onrender.com/docs) and [health endpoint](https://tabprism-api.onrender.com/health) run on Render Free in Singapore. This service was created from the public Git URL. Deploy new commits manually from Render unless automatic deploys are configured later.

The browser sends the CSV directly to FastAPI. The API reads up to 10 MiB of CSV plus one byte for the size check, and does not save uploads in the project. Multipart processing can use temporary disk space. Use public or synthetic data for demos. CORS controls browser access to responses and does not authenticate callers.

1. From the repository root, run `docker build -t tabprism .` and `docker run --rm -p 8000:8000 tabprism`. Check `http://localhost:8000/health` and start the [Vite dev server](../README.md#run-locally) in a second terminal. The container uses [requirements-prod.txt](../requirements-prod.txt) and the committed selector. It needs no raw datasets, training packages or GPU.
2. On Render, use [render.yaml](../render.yaml) to create a free Docker web service. Set `FRONTEND_ORIGIN` to the exact production frontend origin including HTTPS. Update it once the final Vercel address is known. Verify `GET /health` returns `{"status":"ok"}`.
3. On Vercel, import the same repository using the **repository root** and Other preset. [vercel.json](../vercel.json) runs the frontend build and serves `frontend/dist`. The build reads two CSVs under `results/`. Set `VITE_API_URL` to the Render HTTPS origin and redeploy after changes. Leave it empty during local development.
4. Generate the demo CSVs with `python demo_data.py` in the full development environment. Refresh `/workspace` directly, upload the Titanic demo, select `survived` and compare CPU and CPU + GPU with a six-second budget. Also check invalid input, a tiny budget, and mobile layout. The first request after inactivity can take longer.

[GitHub Actions](../.github/workflows/ci.yml) runs the tests, frontend build, Docker build and a real multipart request on pushes and pull requests.

## Frontend smoke check

- Run `npm.cmd run build` in `frontend` to type-check and build the site.
- At desktop and phone widths, tab through navigation and open each section. Check the headings remain visible and only wide tables scroll horizontally.
- Try Titanic with `survived`, 6 seconds and CPU only. Switch to Digits with `target` and CPU + GPU. Confirm the target is visible and settings changes clear old results.
- Set the budget to 0 to check validation, then 0.000001 to check the no-fit message. Reset to clear the file.
