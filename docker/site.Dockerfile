# The site, built as Vercel builds it (npm ci, npm run build in web/) and served by nginx like a static host.
# The networks and solvers (web/public/models, web/public/solver: not in git) come from the working tree, and any
# missing or different from web/assets.json are downloaded from its GitHub release, as on Vercel.
#
#   docker compose up --build site        then open http://localhost:8080

FROM node:24-bookworm-slim AS build
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY shared /app/shared
COPY web /app/web
RUN node scripts/fetch-assets.mjs
RUN npm run build

FROM nginx:1.29-alpine
COPY docker/isolation.conf /etc/nginx/snippets/isolation.conf
COPY docker/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/web/dist /usr/share/nginx/html
EXPOSE 80
