# Headless Chromium (Playwright's image) that visits the site as a person would: types a state for each puzzle,
# checks and solves it, and (with SCANS_DIR) uploads real scans' photos and reads them. No GPU in here, so it runs
# as a computer without WebGPU does (WebAssembly only); limit its CPUs and memory in docker-compose.yml to play a
# slower device.
#
#   docker compose run --rm browser

FROM mcr.microsoft.com/playwright:v1.66.1-noble
WORKDIR /e2e
COPY web/e2e/package.json ./
RUN npm install --no-audit --no-fund
COPY web/e2e/ ./
ENTRYPOINT ["node", "smoke.mjs"]
