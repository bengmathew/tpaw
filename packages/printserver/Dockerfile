# syntax=docker/dockerfile:1.2

FROM node:26-bookworm-slim
USER root
WORKDIR /root

COPY package.json package-lock.json .puppeteerrc.cjs ./
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates unzip \
    && npm ci \
    && ./node_modules/.bin/puppeteer browsers install chrome --install-deps \
    && rm -rf /var/lib/apt/lists/*

COPY tsconfig.json ./
COPY src ./src
RUN npm run build

ENV PORT 8080
EXPOSE 8080
ENTRYPOINT ["node", ".", "serve"]
