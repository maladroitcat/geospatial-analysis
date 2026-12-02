# Chicago Public Library (CPL)

**Organization**:

Chicago Public Library (CPL) serves all the residents of the City of Chicago. They have 81 locations, 4.5M annual visitors, 1M card holders, and 6M items in the collection. CPL is the largest provider of free internet access in the City, with over 900K PC sessions and 3M free wifi sessions annually. In addition, CPL connects patrons with a wide variety of programming, educational and social service supports, including public health (vaccines, Narcan overdose prevention), education, and economic and financial inclusion resources.

**Goals**:

The Chicago Public Library aims to gain a deeper understanding of the communities they serve in order to equitably and effectively allocate resources that cater to the communities' specific needs.

- Exploratory data analysis/visualizations to understand the populations assigned to branches
- Explore cardholder level data to understand usage patterns to help facilitate the refining of resources and programs offered
- Link in transit information to understand which library branches may be underserved by public transit

## The coverage question

*How well do CPL branches cover the city's residents — and where would a new branch help most?*

Coverage here means **geographic reach**: the share of each census tract that lies within a short walk, bike ride or drive of an open branch. The project trains a model on that relationship so any hypothetical branch location can be scored instantly, without re-running the geometry.

## What's in this repo

| Path | What it is |
|---|---|
| `chart/cpl-coverage/` | The Helm chart that deploys the whole project to OpenShift AI: namespace, NooBaa object bucket, S3 data connection, pipeline server, workbenches, Feast feature store, MLflow wiring and the MCP server |
| `argocd/` | The Argo CD Application plus the one-time, per-cluster files (GitOps RBAC, console plugin) |
| `chart/cpl-coverage/files/cpl_coverage_pipeline.ipynb` | The end-to-end pipeline: pull branch locations, city boundaries, census demographics and Mapbox travel-time isochrones; compute per-branch coverage; train and register the XGBoost model; publish results to S3 and Feast |
| `chart/cpl-coverage/files/eda_*.ipynb` | Workbench notebooks: coverage heatmap exploration and the model-endpoint test |
| `feast/` | The Feast feature store definition (branch/tract entities, isochrone feature views) |
| `mcp-server/` | The MCP server that answers coverage questions from the deployed model |
| `model-image/` | Packaging for the model artifact as a container image |
| `data/raw/` | Source data seeded into the project's S3 bucket on first deploy |

## Deploying

The project deploys through GitOps. Once the cluster has OpenShift GitOps, OpenShift AI (with the workbenches, pipelines, Feast and MCP components enabled) and OpenShift Data Foundation's NooBaa object storage:

```sh
oc apply -f argocd/rbac.yaml -f argocd/console-plugins.yaml -f argocd/application.yaml
```

The Argo CD Application then syncs the chart: sync waves bootstrap the namespace and bucket first, provision the data connection, start the pipeline server and workbenches, and finally bring up the MCP server. A one-time seed job uploads `data/raw/` into the bucket.

Two steps stay manual by design:

1. **Run the pipeline** from the *pipelines* workbench (`cpl_coverage_pipeline.ipynb` compiles and submits it). This produces the trained model, coverage results and Feast features.
2. **Deploy the model** from the dashboard (*Models → Deploy model*) as `cov-1`, using the existing **CPL Data** connection with the path `models/coverage-model/`.

The MCP server and the endpoint-test notebook expect that deployment to be named `cov-1` with token authentication on.

## Credits

Danielle Hahn

## Abby Reynolds

Rajvi Shah

Tasnim
