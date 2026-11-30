# COES-SEIN Big Data — Alerta Temprana de Redespacho Térmico y Congestión Nodal (2–4 h)

Plataforma analítica y operativa de extremo a extremo para el **Sistema Eléctrico Interconectado Nacional (SEIN — COES Perú)** que anticipa episodios de congestión de transmisión y redespacho térmico forzado con horizonte de **2 a 4 horas** (bloques de 30 minutos). Combina procesamiento por lotes (**AWS Glue 4.0 + Medallion + Star Schema**), inferencia en tiempo real (**PySpark Structured Streaming** bajo Arquitectura Lambda) y visualización dual (**DuckDB `httpfs` + Streamlit Community Cloud**).

- **Dashboard público en vivo (Streamlit Community Cloud):** https://bigdaata-bbvfqx7dnwcgv6iapv7svx.streamlit.app/
- **Métricas verificadas en test fuera de muestra 2024** (`evidencias_modelo/` y [paridad_local_vs_aws.json](evidencias/aws/paridad_local_vs_aws.json), régimen operativo `recalibrado_60d_max_fp_3_sem` con mitigación $\alpha = 10\%$):
  - **Recall (bloques):** `36.53 %` (`TP = 472`, `FN = 820`)
  - **Precisión (bloques):** `85.66 %` (`FP = 79`, `TN = 9,341`)
  - **Control de fatiga operativa:** `2.48 FP/sem` (meta $\le 3.0\text{ FP/sem}$)
  - **Sobrecosto neto / día observable (2024):** `S/ 68,267.02 / día` (`223` días observables en predicciones 2024; exposición bruta `S/ 85,558.54 / día`)
  - **Ahorro neto potencial ($\alpha = 10\%$):** `S/ 644,835` (`4.24 %` sobre el sobrecosto neto 2024)
  - **Paridad contable Local vs. AWS Glue 4.0 (2021–2024):** `S/ 0.00` de divergencia (`PASS`)

---

## 1. Arquitectura Lambda

```mermaid
flowchart LR
    subgraph BATCH["Capa por Lotes (Batch - Historia 2021-2024)"]
        B1["Datos COES A1-A4 y B1-B4<br/>(s3://.../bronze/)"] --> B2["AWS Glue 4.0 Job<br/>coes-pipeline-batch<br/>(scripts/glue_runner.py)"]
        B2 --> B3["Medallion S3<br/>silver/ y gold/"]
        B3 --> B4["Esquema Estrella<br/>(serving/star_schema/)"]
        B3 --> B5["Modelo RandomForest<br/>(PipelineModel)"]
    end

    subgraph SPEED["Capa de Velocidad (Speed - Tiempo Real 30 min)"]
        S1["Portal Web Local :8502<br/>(src/streaming/portal_ingesta.py)<br/>o CLI simular_llegada_bloques.py"] --> S2["Inbox JSON<br/>lake_v2/streaming/inbox/"]
        S2 --> S3["PySpark Structured Streaming<br/>(src/streaming/inferencia_streaming.py)<br/>Checkpoint + PipelineModel.load()"]
        B5 -.-> S3
        S3 --> S4["Micro-lotes Parquet<br/>serving/streaming_alerts/"]
    end

    subgraph SERVING["Capa de Servicio (Serving - Read-Only TLS)"]
        B4 --> V1["DuckDB httpfs<br/>(USE_SSL true + IAM Read-Only)"]
        S4 --> V1
        V1 --> V2["Dashboard Streamlit Cloud :8501<br/>(src/dashboard/app.py)<br/>5 Pestanas · Modo Dual S3 / Local"]
    end
```

### Justificación técnica

1. **¿Por qué Arquitectura Lambda?** El entrenamiento *walk-forward*, la ingeniería de rezagos temporales sin fuga, el cálculo de valores SHAP y la conciliación contable requieren procesar **4 años históricos (52,608 bloques de 30 min)** y recalibrar umbrales frente a *Prior Shift*, lo cual pertenece a la **Capa por Lotes** (`coes-pipeline-batch`). En operación diaria no es viable re-ejecutar todo el historial para puntuar un único bloque de 30 minutos: la **Capa de Velocidad** reutiliza el `PipelineModel` ya entrenado mediante Structured Streaming para emitir alertas en segundos con garantía *exactly-once* vía *checkpoint*.
2. **Desacoplamiento e IAM Read-Only:** El dashboard público desplegado en Streamlit Community Cloud opera con un usuario IAM (`coes-dashboard-reader`) restringido exclusivamente a `s3:ListBucket` y `s3:GetObject` sobre `serving/star_schema/*` y `serving/streaming_alerts/*`. La carga interactiva de eventos crudos se aísla en el productor local (`src/streaming/portal_ingesta.py` en el puerto `8502`), validando el contrato de las 24 variables predictoras (`PREDICTOR_COLS`) y anulando variables de fuga futura (`evento_termico_nop`, `inicio_termico_nop`) antes de depositar los JSON en `inbox/`.

---

## 2. Estructura del Repositorio

```text
BigDaata/
├── config/                     # Perfiles de ejecución Spark/ETL (local_dev, distributed_managed, etc.)
├── data/
│   ├── demo_samples/           # 4 CSVs inspeccionables para el Portal de Ingesta (normal, vigilancia, crítico, lote 4h)
│   ├── manifests/              # Manifiestos SHA-256 de integridad Bronze (bronze_sha256.json, bronze_real_sha256.json)
│   └── sample/                 # Subconjunto ligero versionado para pruebas rápidas locales sin S3
├── evidencias/
│   ├── aws/                    # Reportes de paridad, política TLS, Block Public Access, IAM, Cost Explorer y Glue runs
│   ├── benchmarks/             # Benchmark de compactación anual Parquet (benchmark_compactacion.py)
│   └── escalabilidad/          # Corridas local_scale_100x Silver/Gold
├── evidencias_modelo/          # Métricas walk-forward, comparativa MLlib, SHAP (JSON + PNGs) y backtest económico 2024
├── evidencias_serving/         # Resumen y reconciliación contable del Esquema Estrella (star_schema_summary.json)
├── infra/terraform/            # IaC AWS desde cero (S3 TLS, IAM mínimo privilegio, AWS Glue 4.0, AWS Budgets)
├── scripts/                    # CLI de empaquetado Glue, Glue runner, paridad nube, simulador y utilidades streaming
├── src/
│   ├── ingestion/              # Conectores e ingesta COES Parte A (A1-A4) y Parte B (B1-B4)
│   ├── etl/                    # Pipeline Medallion (pipeline.py, gold_*, quality_checks.py)
│   ├── ml/                     # Feature engineering, walk-forward CV, entrenamiento MLlib, SHAP y backtest económico
│   ├── serving/                # Constructor Star Schema (build_star_schema.py) y vistas DuckDB (semantic_views.sql)
│   ├── streaming/              # Motor Structured Streaming (inferencia_streaming.py) y Portal Web (portal_ingesta.py)
│   └── dashboard/              # Dashboard público Streamlit + DuckDB dual S3/Local + requirements cloud liviano
├── tests/                      # 14 suites pytest (contratos Gold, ML antifuga, Star Schema, Terraform/Glue, Streaming)
├── requirements.txt            # Dependencias completas de ingeniería de datos, ML, SHAP, DuckDB y Streamlit
└── run_pipeline.sh             # Script bash para corrida batch secuencial (orientado a Linux/macOS/Git Bash)
```

---

## 3. Prerrequisitos e Instalación desde Cero

### Software requerido

- **Python:** `3.10.x` (el entorno validado utiliza Python `3.10.0` con `pyspark==3.5.1`).
- **Java / JDK:** OpenJDK 17 (compatible con PySpark `3.5.1`).
- **Git:** cliente Git reciente.
- **Para el despliegue Cloud (Flujo B):** AWS CLI v2 (`aws configure`) y Terraform `>= 1.5.0`.

### Clonación e instalación de dependencias

**Linux / macOS:**

```bash
git clone https://github.com/cyonalva20/BigDaata.git
cd BigDaata
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell):**

```powershell
git clone https://github.com/cyonalva20/BigDaata.git
cd BigDaata
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

> **Nota crítica para Windows (PySpark + Hadoop + UTF-8):**
> Si tienes un Spark global instalado (`SPARK_HOME`) o ejecutas PySpark/Hadoop en Windows, configura estas variables en tu sesión de PowerShell antes de correr Spark o `pytest`:
>
> ```powershell
> Remove-Item Env:SPARK_HOME -ErrorAction SilentlyContinue
> $env:HADOOP_HOME = "C:\hadoop"                  # Carpeta que contiene bin\winutils.exe y bin\hadoop.dll
> $env:PATH = "C:\hadoop\bin;$env:PATH"
> $env:PYSPARK_PYTHON = "$PWD\.venv\Scripts\python.exe"
> $env:PYSPARK_DRIVER_PYTHON = "$PWD\.venv\Scripts\python.exe"
> $env:PYTHONUTF8 = "1"
> $env:PYTHONIOENCODING = "utf-8"
> ```

---

## 4. Guía Paso a Paso de Reproducción

Los cuatro flujos siguientes pueden ejecutarse de forma independiente según el componente que se desee validar.

### Flujo A — Reproducción Local del Pipeline Batch (Medallion -> ML -> Star Schema)

> **Sobre los datos completos (`lake_v2/`):** Por tamaño de almacenamiento en Bronze/Silver/Gold, el directorio `lake_v2/` está excluido en `.gitignore`. Para reproducir en local cuentas con tres opciones:
> 1. **Prueba rápida reproducible sin descargas externas:** usar `data/sample/` incluido en el repo.
> 2. **Corrida completa (`lake_v2/`):** colocar los insumos Bronze COES en `lake_v2/bronze/`, verificar el manifiesto [bronze_real_sha256.json](data/manifests/bronze_real_sha256.json) y ejecutar las etapas completas.
> 3. **Sincronizar solo la capa de servicio desde S3** (si tienes acceso al bucket):
>    ```bash
>    aws s3 sync s3://<TU_BUCKET>/serving/star_schema/ lake_v2/serving/star_schema/
>    ```

#### Opción A.1 — Smoke run rápido con `data/sample/`

En Linux/macOS/Git Bash:

```bash
./run_pipeline.sh data/sample local_dev
```

#### Opción A.2 — Corrida batch completa sobre `lake_v2/` (etapas paso a paso)

```bash
# 1. Verificar integridad SHA-256 de Bronze
python scripts/verificar_manifiesto.py \
  --bronze lake_v2/bronze \
  --manifest data/manifests/bronze_real_sha256.json

# 2. ETL Medallion (Bronze -> Silver -> Gold)
python src/etl/pipeline.py \
  --input lake_v2/bronze \
  --output lake_v2 \
  --profile local_dev \
  --stage all

# 3. Feature Engineering sin fuga (24 variables predictoras)
python src/ml/feature_engineering.py \
  --input lake_v2/gold/gold_feature_store_30min \
  --output lake_v2/gold/ml_features_30min \
  --summary-out evidencias_modelo/feature_engineering_summary.json

# 4. Entrenamiento comparativo en PySpark MLlib + Walk-Forward CV + recalibración 60d
python src/ml/entrenamiento_modelo.py \
  --input lake_v2/gold/ml_features_30min \
  --output lake_v2/gold/ml_outputs \
  --summary-out evidencias_modelo/comparativa_modelos.json \
  --n-boot 1000 \
  --seed 42

# 5. Explicabilidad SHAP + análisis económico FP vs. FN
python src/ml/explicabilidad_y_costos.py \
  --features-input lake_v2/gold/ml_features_30min \
  --feature-store-input lake_v2/gold/gold_feature_store_30min \
  --preds-input lake_v2/gold/ml_outputs/predicciones_test_2024.parquet \
  --output-parquet lake_v2/gold/ml_outputs/predicciones_alerta_30min_shap.parquet \
  --summary-out evidencias_modelo/explicabilidad_y_costos.json \
  --fig-dir evidencias_modelo/shap

# 6. Backtest económico 2024 y monitoreo de deriva PSI
python src/ml/backtest_economico.py \
  --features-input lake_v2/gold/ml_features_30min \
  --feature-store-input lake_v2/gold/gold_feature_store_30min \
  --preds-shap-input lake_v2/gold/ml_outputs/predicciones_alerta_30min_shap.parquet \
  --comparativa-json evidencias_modelo/comparativa_modelos.json \
  --explicabilidad-json evidencias_modelo/explicabilidad_y_costos.json \
  --output-dir lake_v2/gold/ml_outputs \
  --summary-out evidencias_modelo/backtest_economico_2024.json

# 7. Construcción del Esquema Estrella en Capa Serving
python src/serving/build_star_schema.py \
  --gold-input lake_v2/gold \
  --serving-output lake_v2/serving/star_schema \
  --summary-out evidencias_serving/star_schema_summary.json
```

---

### Flujo B — Despliegue en AWS (Terraform + Glue 4.0 + Auditoría de Paridad)

1. **Configurar variables Terraform (sin subir secretos a Git):**

   Copia [terraform.tfvars.example](infra/terraform/terraform.tfvars.example) hacia `infra/terraform/terraform.tfvars` (ignorado en `.gitignore`):

   ```hcl
   aws_region             = "us-east-1"
   bucket_name            = "<TU_BUCKET_S3_UNICO>"
   budget_limit_usd       = 15
   alert_email            = "<TU_CORREO_ALERTAS>"
   glue_worker_type       = "G.1X"
   glue_number_of_workers = 2
   ```

2. **Desplegar infraestructura y empaquetar código:**

   ```bash
   cd infra/terraform
   terraform init
   terraform plan -out=tfplan
   terraform apply tfplan
   cd ../..

   # Empaquetar src/ (excluye dashboard/, __pycache__, *.pyc) -> dist/src.zip
   python scripts/empaquetar_src_glue.py
   ```

3. **Subir artefactos a S3 y ejecutar el Job serverless en AWS Glue 4.0:**

   ```bash
   aws s3 cp dist/src.zip s3://<TU_BUCKET_S3_UNICO>/scripts/src.zip
   aws s3 cp scripts/glue_runner.py s3://<TU_BUCKET_S3_UNICO>/scripts/glue_runner.py
   aws s3 sync lake_v2/bronze/ s3://<TU_BUCKET_S3_UNICO>/bronze/

   # Ejecutar las 6 etapas en AWS Glue 4.0 (coes-pipeline-batch)
   aws glue start-job-run --job-name coes-pipeline-batch
   ```

   *(Para validar localmente el plan de etapas sin ejecutar en la nube: `python scripts/glue_runner.py --BUCKET <TU_BUCKET_S3_UNICO> --dry-run`.)*

4. **Descargar evidencias generadas en la nube y verificar paridad matemática ($\text{tol} = \text{S/ } 0.01$):**

   ```bash
   aws s3 sync s3://<TU_BUCKET_S3_UNICO>/evidencias_run/ evidencias/aws/run_outputs/

   python scripts/verificar_paridad_nube.py \
     --local-evidencias evidencias \
     --local-modelo evidencias_modelo \
     --local-serving evidencias_serving \
     --cloud-dir evidencias/aws/run_outputs \
     --out evidencias/aws/paridad_local_vs_aws.json
   ```

5. **Seguridad y FinOps:**
   - **Seguridad:** El bucket S3 aplica `Block Public Access` total ([main.tf](infra/terraform/main.tf)), cifrado en reposo `AES256`, política `DenyInsecureTransport` (`aws:SecureTransport = false`), ciclo de vida para `tmp/` a 7 días, rol dedicado de Glue (`AWSGlueServiceRole-COES`) y usuario de dashboard restringido exclusivamente a `serving/star_schema/*` y `serving/streaming_alerts/*` ([iam.tf](infra/terraform/iam.tf)).
   - **FinOps:** Tanto S3 como AWS Glue 4.0 son *serverless* (cómputo en **$0.00 en reposo** fuera de ejecuciones) y están protegidos por `aws_budgets_budget` ([budgets.tf](infra/terraform/budgets.tf)). Para desmontar completamente los recursos creados:
     ```bash
     cd infra/terraform
     terraform destroy
     ```

---

### Flujo C — Ejecución del Dashboard (Modo Local y Modo S3 Cloud)

#### 1. Modo Local (leyendo `lake_v2/serving/star_schema/`)

```bash
streamlit run src/dashboard/app.py
```

O especificando un directorio personalizado:

```bash
streamlit run src/dashboard/app.py -- --serving-dir lake_v2/serving/star_schema
```

#### 2. Modo S3 Read-Only (local o Streamlit Community Cloud)

Configura las variables de entorno o crea `.streamlit/secrets.toml` (ignorado en `.gitignore`) con credenciales del usuario IAM `coes-dashboard-reader` (puedes obtenerlas tras aplicar Terraform con `terraform output -raw dashboard_access_key_id` y `terraform output -raw dashboard_secret_access_key`):

```toml
COES_S3_BUCKET = "<TU_BUCKET_S3_UNICO>"
COES_S3_PREFIX = "serving/star_schema"
AWS_ACCESS_KEY_ID = "<TU_ACCESS_KEY_ID>"
AWS_SECRET_ACCESS_KEY = "<TU_SECRET_ACCESS_KEY>"
AWS_DEFAULT_REGION = "us-east-1"
```

> **Nota para Streamlit Community Cloud:** La aplicación desplegada usa `src/dashboard/app.py` como *Main file path* y [src/dashboard/requirements.txt](src/dashboard/requirements.txt) (`streamlit`, `duckdb`, `plotly`, `pandas`, `pyarrow`), evitando instalar `pyspark` o `shap` en el contenedor liviano de visualización.

---

### Flujo D — Demostración E2E en Tiempo Real (Capa de Velocidad)

1. **Generar los 4 archivos CSV inspeccionables** en [data/demo_samples/](data/demo_samples):

   ```bash
   python scripts/generar_muestras_ingesta.py
   ```

2. **Reiniciar a estado limpio** (`inbox/`, `checkpoint/`, `streaming_alerts/` y opcionalmente S3):

   ```bash
   # Solo local
   python scripts/reset_demo_streaming.py

   # Local + prefijo serving/streaming_alerts/ en S3
   python scripts/reset_demo_streaming.py --include-s3 --bucket <TU_BUCKET_S3_UNICO>
   ```

3. **Encender el motor PySpark Structured Streaming** (Terminal 1):

   ```bash
   # Modo local
   python src/streaming/inferencia_streaming.py --processing-time "5 seconds"

   # Modo híbrido sincronizando micro-lotes Parquet hacia S3 para la Pestaña 5 en Cloud
   python src/streaming/inferencia_streaming.py --processing-time "5 seconds" --sync-s3 --bucket <TU_BUCKET_S3_UNICO>
   ```

4. **Inyectar eventos crudos** (Terminal 2 — elige Portal Web o CLI):

   - **Opción D.1 — Portal Web Local de Ingesta (puerto `8502`):**
     ```bash
     streamlit run src/streaming/portal_ingesta.py --server.port 8502
     ```
     Permite subir CSV/JSON o cargar `data/demo_samples/`, editar variables SHAP clave en vivo, ejecutar escenarios y monitorear `inbox/` vs. `streaming_alerts/`.

   - **Opción D.2 — Productor CLI (`simular_llegada_bloques.py`):**
     ```bash
     # 4 modos disponibles: replay | estres | demo_completa | rafaga
     python scripts/simular_llegada_bloques.py --modo demo_completa --intervalo 4.0
     python scripts/simular_llegada_bloques.py --modo rafaga --cantidad 6
     python scripts/simular_llegada_bloques.py --modo replay --cantidad 5 --intervalo 2.0
     python scripts/simular_llegada_bloques.py --modo estres --cantidad 1 --multiplicador 3.0
     ```

5. **Visualizar en vivo:** abre la pestaña **"5. Monitor en Vivo (Capa de Velocidad)"** en el dashboard (`http://localhost:8501` o en Streamlit Community Cloud). Su fragmento `@st.fragment(run_every=5)` actualiza automáticamente las 3 bandas (`NORMAL`, `VIGILANCIA`, `ALERTA_CRITICA`) y la tabla de trazabilidad (`origen_archivo`, `brecha_term_cara_mw`, `ratio_term_ejec_vs_prog`, `cmg_spread_p90_p50_t`).

---

## 5. Suite de Pruebas Automatizadas

Ejecución completa (en Windows asegúrate de aplicar la nota de `SPARK_HOME`, `HADOOP_HOME` y `PYSPARK_PYTHON` indicada en la sección 3):

```bash
pytest -v
```

Ejecución focalizada por dominio:

```bash
pytest tests/test_terraform_y_glue.py -v
pytest tests/test_dashboard_queries.py -v
pytest tests/test_streaming_lambda.py -v
```

| Archivo de prueba | Cobertura verificada |
| :--- | :--- |
| [test_gold_contracts.py](tests/test_gold_contracts.py) | Regresión, grilla de 30 min, particiones y contratos de la capa Gold |
| [test_feature_engineering.py](tests/test_feature_engineering.py) | 24 variables predictoras sin fuga futura y rezagos causales |
| [test_walk_forward_cv.py](tests/test_walk_forward_cv.py) | 4 folds temporales con embargo de 4 h y block bootstrap diario |
| [test_calibracion_y_modelo.py](tests/test_calibracion_y_modelo.py) | Selección pre-2024 sin fuga de test y recalibración ante Prior Shift |
| [test_explicabilidad_y_costos.py](tests/test_explicabilidad_y_costos.py) | Valores SHAP, costos de arranque y asimetría FP vs. FN |
| [test_backtest_y_contratos_ml.py](tests/test_backtest_y_contratos_ml.py) | Backtest económico 2024, deriva PSI y contratos hacia Fase 4 |
| [test_star_schema.py](tests/test_star_schema.py) | Integridad referencial del Esquema Estrella y preservación `NULL` en censura |
| [test_dashboard_queries.py](tests/test_dashboard_queries.py) | Consultas DuckDB, reconciliación económica, modo dual S3/Local, timeouts `httpfs` y caché selectivo |
| [test_streaming_lambda.py](tests/test_streaming_lambda.py) | Micro-lotes con `PipelineModel` real, checkpoint anti-duplicados, simulador multi-fase y portal E2E |
| [test_empaquetado_glue.py](tests/test_empaquetado_glue.py) | Empaquetado `dist/src.zip` excluyendo `dashboard/` y manifiesto SHA-256 |
| [test_terraform_y_glue.py](tests/test_terraform_y_glue.py) | Políticas TLS/IAM en Terraform, `--dry-run` de `glue_runner.py` y detección de divergencias en paridad |
| [test_linaje_y_seccion5.py](tests/test_linaje_y_seccion5.py) | Trazabilidad de linaje de datos Medallion y contratos de sección |
| [test_trazabilidad_seccion6.py](tests/test_trazabilidad_seccion6.py) | Trazabilidad documental y métricas de evaluación |
| [test_cierre_fase4_anexo_b.py](tests/test_cierre_fase4_anexo_b.py) | Validaciones de cierre de Capa Semántica y Anexo B |

---

## 6. Mapa de Evidencias Auditables

| Categoría | Archivo de evidencia | Qué respalda |
| :--- | :--- | :--- |
| **AWS — Paridad** | [evidencias/aws/paridad_local_vs_aws.json](evidencias/aws/paridad_local_vs_aws.json) | Paridad contable (`diff = 0.0` S/ en 2021–2024) y de conteos entre ejecución local y AWS Glue 4.0 |
| **AWS — Ejecuciones Glue** | [evidencias/aws/glue_job_runs.json](evidencias/aws/glue_job_runs.json) | Historial de corridas de `coes-pipeline-batch` (Glue 4.0, `SUCCEEDED`) |
| **AWS — Seguridad S3/IAM** | [s3_bucket_policy_tls.json](evidencias/aws/s3_bucket_policy_tls.json), [s3_public_access_block.json](evidencias/aws/s3_public_access_block.json), [iam_glue_least_privilege.json](evidencias/aws/iam_glue_least_privilege.json) | TLS obligatorio, bloqueo de acceso público y políticas IAM de mínimo privilegio |
| **AWS — FinOps** | [evidencias/aws/cost_explorer_resumen.json](evidencias/aws/cost_explorer_resumen.json) | Consumo real registrado en AWS Cost Explorer por servicio (S3, Glue, CloudWatch) |
| **AWS — Salidas nube** | [evidencias/aws/run_outputs/](evidencias/aws/run_outputs) | Artefactos JSON y gráficas SHAP descargadas desde `s3://.../evidencias_run/` |
| **ETL y Escalabilidad** | [run_1x_gold.json](evidencias/run_1x_gold.json), [run_100x_silver.json](evidencias/escalabilidad/run_100x_silver.json), [run_100x_gold.json](evidencias/escalabilidad/run_100x_gold.json) | Contratos Gold (`52,608` bloques, `36,336` observables) y pruebas de escalabilidad 100x |
| **Benchmark Parquet** | [evidencias/benchmarks/compactacion_anual.json](evidencias/benchmarks/compactacion_anual.json) | Comparativa de lectura y compactación anual de archivos Parquet |
| **ML, SHAP y Backtest** | [comparativa_modelos.json](evidencias_modelo/comparativa_modelos.json), [explicabilidad_y_costos.json](evidencias_modelo/explicabilidad_y_costos.json), [backtest_economico_2024.json](evidencias_modelo/backtest_economico_2024.json) | Comparativa GBT/RF/LR, análisis SHAP global/local (`fig_4_3_shap_*.png`) y backtest económico 2024 |
| **Capa Semántica** | [evidencias_serving/star_schema_summary.json](evidencias_serving/star_schema_summary.json) | Conteos de las 7 tablas del Esquema Estrella, claves huérfanas (`0`) y reconciliación contable |
