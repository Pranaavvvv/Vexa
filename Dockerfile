# Vexa server image.
#   docker build -t vexa .
#   docker run -p 8080:8080 -v vexa-data:/data vexa
# Stage 1 compiles the server and CLI; stage 2 is a small runtime image with just the binaries.
FROM rust:1-bookworm AS build
WORKDIR /src
COPY . .
RUN cargo build --release --locked -p vexa-server -p vexa-cli \
 && cp target/release/vexa-server target/release/vexa-cli /usr/local/bin/

FROM debian:bookworm-slim
RUN useradd --system --create-home vexa \
 && mkdir /data && chown vexa /data
COPY --from=build /usr/local/bin/vexa-server /usr/local/bin/vexa-cli /usr/local/bin/
USER vexa
ENV VEXA_DATA_DIR=/data \
    VEXA_LISTEN=0.0.0.0:8080 \
    VEXA_FSYNC=always
VOLUME /data
EXPOSE 8080
# `docker stop` sends SIGTERM: the server finishes requests, flushes and exits cleanly.
CMD ["vexa-server"]
