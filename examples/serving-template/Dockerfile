# 多阶段确定性构建：独立部署用。复制本目录为独立仓库后按需改 base 镜像。
ARG GO_VERSION=1.26
FROM golang:${GO_VERSION}-bookworm AS build
WORKDIR /src
COPY go.mod go.sum ./
# 独立仓去掉 replace 后取消下行注释以利用构建缓存：
# RUN go mod download
COPY . .
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /out/leaves-serving .

FROM gcr.io/distroless/static-debian12:nonroot
USER nonroot:nonroot
COPY --from=build /out/leaves-serving /leaves-serving
EXPOSE 8080
ENV LEAVES_HTTP_ADDR=:8080 \
    LEAVES_MAX_BATCH=4096 \
    LEAVES_MAX_BODY_BYTES=4194304 \
    LEAVES_READ_HEADER_TIMEOUT=5s \
    LEAVES_READ_TIMEOUT=10s \
    LEAVES_WRITE_TIMEOUT=30s \
    LEAVES_IDLE_TIMEOUT=60s \
    LEAVES_SHUTDOWN_GRACE=10s
ENTRYPOINT ["/leaves-serving"]
