# research.notorganic.info: static research hub built from this repository.
# Build context: the repository root (Railway GitHub deploy, or `railway up` from a clone).
FROM python:3.12-slim AS build
ARG RAILWAY_GIT_COMMIT_SHA=""
WORKDIR /repo
RUN pip install --no-cache-dir "pygments==2.21.0" "markdown==3.11.4"
COPY . /repo
RUN python site/build.py --repo /repo --out /site ${RAILWAY_GIT_COMMIT_SHA:+--ref "$RAILWAY_GIT_COMMIT_SHA"}

FROM caddy:2.11.7-alpine
COPY --from=build /site /srv
COPY site/Caddyfile /etc/caddy/Caddyfile
ENV PORT=8080
EXPOSE 8080
CMD ["caddy", "run", "--config", "/etc/caddy/Caddyfile", "--adapter", "caddyfile"]
