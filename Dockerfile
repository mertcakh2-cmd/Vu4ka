# Vu4ka compiler image: vkac + glslang, so `--spv` works out of the box.
#
#   docker build -t vu4ka .
#   docker run --rm -v "$PWD":/work vu4ka build examples/3d/lit_mesh.vkal -o build --spv
FROM python:3.12-alpine

LABEL org.opencontainers.image.title="Vu4ka" \
      org.opencontainers.image.description="Vu4ka graphics language compiler (vkac) with glslang" \
      org.opencontainers.image.licenses="MIT"

# glslangValidator: used by `vkac build --spv`
RUN apk add --no-cache glslang

COPY compiler/vkac.py /opt/vu4ka/vkac.py
COPY examples /opt/vu4ka/examples
COPY docs /opt/vu4ka/docs
RUN printf '#!/bin/sh\nexec python3 /opt/vu4ka/vkac.py "$@"\n' > /usr/local/bin/vkac \
 && chmod +x /usr/local/bin/vkac

# Your project is mounted here
WORKDIR /work

ENTRYPOINT ["vkac"]
CMD ["--help"]
