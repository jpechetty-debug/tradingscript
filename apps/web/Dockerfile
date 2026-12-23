FROM node:22-bookworm-slim
WORKDIR /terminal/apps/web
COPY apps/web/package*.json ./
RUN npm ci
COPY apps/web ./
COPY shared /terminal/shared
ENV NEXT_TELEMETRY_DISABLED=1
RUN npm run build
CMD ["npm","start"]
