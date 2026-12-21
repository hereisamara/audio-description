FROM mambaorg/micromamba:2.10.0
RUN micromamba install -y -n base -c conda-forge "python=3.11" "ffmpeg>=6,<9" && \
    micromamba clean --all --yes
WORKDIR /app
COPY demo_app/server.py demo_app/benchmarks.py /app/demo_app/
COPY demo_app/web/ /app/demo_app/web/
COPY docs/benchmarks/ /app/docs/benchmarks/
COPY examples/studio-showcase/ /app/examples/studio-showcase/
EXPOSE 7860
CMD ["python", "-m", "demo_app.server", "--host", "0.0.0.0", "--example", "/app/examples/studio-showcase"]
