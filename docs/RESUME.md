# Retomar aquí — estado a 2026-10-14

Un sitio para volver. Todo lo de abajo está verificado contra el código o contra los
artefactos en disco, no recordado. Lo que no esté medido lo dice explícitamente.

**Rama:** `feature/manifold-region-discovery` · **último commit:** `0573efb`
**Nada corriendo en el cluster.** La cadena está parada en la etapa 3.

Documentos hermanos: `docs/review_checklist.md` (los tres reviews, punto por punto),
`docs/unisteer_data.md` (pool, activaciones y filtros de etiquetas, con los números para
el paper), `docs/steering_history.md` (el cuaderno de laboratorio — mirarlo primero,
siempre).

---

## 0. Lo más importante que se sabe ahora: las etapas funcionan, el relevo no

**La etapa 3 (el smoke test) completó su trabajo end-to-end** — job 47300056, log en
`chain_logs/stage3-47300056.log`, terminando en `[steering] done.`. Todo lo nuevo
funcionó sobre GPU por primera vez:

- región de confianza de Mahalanobis aplicada (τ=29.34) dentro del bucle;
- `--max-heldout 2` efectivo (40→2 por dirección);
- las 16 generaciones hechas, `round_selection.csv` y `candidates.csv` escritos;
- el filtro **registrando** sin descartar: `mahalanobis filter tau=43.111: 16/16 pass (100.0%)`;
- el análisis completo, incluido el drift a α=0 — corrected **+0.799** vs naive **+0.095**
  (n=2), que es la dirección y el orden de magnitud del +1.15 ΔGRAVY ya conocido.

**Pero el job se marcó FAILED de todas formas**, y `chain_step.sh` no llegó a imprimir su
`[chain] ===== stage 3 finished rc=… =====` ni a encolar la etapa 4. Es decir: **el fallo
está en el wrapper de la cadena, después de que la etapa termine bien, y sigue sin
diagnosticar.** Hipótesis viva: el trap de EXIT del script de etapa mueve el `.out/.err`
del job de la cadena mientras SLURM lo tiene abierto, y el epílogo del job falla al
cerrarlo. Confirmado que el trap sí mueve esos ficheros; no confirmado que sea la causa.

**Consecuencia práctica: lanza las etapas una a una.** El trabajo se hace; lo único que no
ocurre es el relevo automático.

```bash
sbatch scripts/cluster/chain_step.sh 4     # y así sucesivamente
```

---

## 1. Lo primero al volver: desbloquear la cadena

```bash
squeue -u $USER                                    # confirmar que sigue vacío
sbatch scripts/cluster/chain_step.sh 3             # reanudar en la etapa 3
```

**Por qué está parada.** La etapa 2 **hizo su trabajo** y el job murió después, sin dejar
rastro de la causa. Qué se sabe:

- Descartado: la fontanería de `--exec` devuelve 0 limpiamente (probado con `--exec 0` en
  nodo de login).
- Hipótesis principal: los scripts de etapa fueron escritos para **ser** el job. Cada uno
  sourcea `env_mn5.sh`, que instala un trap de EXIT que mueve
  `$SLURM_JOB_NAME-$SLURM_JOB_ID.{out,err}` al directorio `launches/` del run. Corriendo
  inline, ese trap **reubica el log del propio job de la cadena mientras la cadena sigue
  escribiendo en él**.
- Mitigado en `0573efb`: cada etapa escribe ahora a `$GLP_RUNS_ROOT/chain_logs/stage<N>-<jobid>.log`,
  y `set -e` está levantado alrededor de la llamada para que el código de salida se
  **imprima y se atribuya** en vez de abortar en un punto indistinguible de un bug de la
  cadena.
- **Sigue sin diagnosticar la causa raíz.** Si la etapa 3 vuelve a morir igual, el log de
  etapa dirá el `rc` y de quién es.

### Estado de las 15 etapas

| etapa | qué | estado |
|---|---|---|
| 0 | ajuste de Mahalanobis | ✅ `mahalanobis.pt`, p99/p50 = 3.01, p95 = 29.34 |
| 1 | contrastes de termoestabilidad + solubilidad | ✅ ambos en disco, separación +2.48 / +2.50 pool SD |
| 2 | rebuild de termoestabilidad length-matched | ✅ gap +0.37 → **−0.10** pool SD, separación +2.39, ‖v‖=3.70 |
| 3 | SMOKE: todos los flags nuevos | ✅ trabajo completo (job 47300056); el job se marcó FAILED por el wrapper, ver §0 |
| 4–5 | Exp B termoestabilidad / solubilidad, `--max-heldout 15` | ⬜ **aquí** |
| 6–7 | folding de ambos | ⬜ |
| 8 | región de confianza Mahalanobis (τ=p95) | ⬜ |
| 9 | **guided, sin etapa de corrección** | ⬜ el de mayor valor para el paper |
| 10–11 | selección por ronda: `glp` y su control `random` | ⬜ |
| 12–14 | best-of-4: `glp` / `mahalanobis` / `random` | ⬜ |

**La etapa 3 es un smoke test, no un resultado.** Existe para reventar antes de que las
etapas 4+ gasten presupuesto.

### Avisos que no se pueden saltar al leer los resultados

- **Son pilotos.** La canónica son 40 inicios/dirección (1120 generaciones, ~5h en
  `acc_bsccs`). Nada de ese tamaño entra en el tope de 2h de `acc_debug`, así que n=15
  (n=8 con selección por ronda, n=5 en best-of-N). Intervalos más anchos — **no citarlos
  contra la canónica como si fueran el mismo experimento.** Promover lo que sobreviva a
  `acc_bsccs` a n completo antes de reportarlo.
- **`--candidate-select-by random` no es opcional.** Best-of-N mejora en parte solo por
  haber tirado N veces; sin ese brazo una ganancia con `glp` no es atribuible al prior.
- **El filtro de Mahalanobis marca, no descarta.** La tasa de paso es un *resultado*
  (`pass_rate_*`), nunca un paso de selección — es el finding 4 aplicado a un filtro
  nuevo. `--mahalanobis-reject` existe pero avisa.
- **`acc_debug` limita jobs ENVIADOS, no solo en ejecución.** Por eso la cadena se
  autoencola en vez de usar `--dependency=afterok`, que sbatch rechaza.

---

## 2. Los cinco ítems de la lista de trabajo

| ítem | estado |
|---|---|
| añadir termoestabilidad y solubilidad | ✅ registradas y testeadas (`9f9ca9f`); contrastes construidos; **runs sin lanzar** (etapas 4–5) |
| centrarnos solo en diff-of-means de propiedades biológicas | ✅ decisión de alcance, aplicada — nada de Exp A en la cadena |
| aplicar filtrado de Mahalanobis | ✅ implementado en los dos sitios (`e3b67b6`, `14788b9`); **sin medir** (etapa 8 + columnas registradas en 4–14) |
| aplicar el GLP para selección | ✅ implementado en los dos niveles; **sin medir** (etapas 10–14) |
| steering on-manifold directo con GLP, sin corrección | ✅ implementado (`7319523`, `14788b9`); **sin medir** (etapa 9) |

Todo implementado, nada medido. Cada palanca es un flag independiente, apagado por
defecto, para que "las dos / ambos niveles" se corra como factorial y siga siendo
atribuible. **Cualquier invocación previa reproduce byte a byte**: sin flags nuevos, nada
de esto se ejecuta y el esquema del CSV no cambia.

### Flags nuevos de `run_steering.py`

```
--steer-mode {clamp,guided}      guided = una integración guiada, sin glp_correct;
                                 alpha ES la escala de guidance (un job barre la rejilla)
--mahalanobis [PATH]             sin valor -> <checkpoints>/mahalanobis.pt
--mahalanobis-tau p95            región de confianza dentro del bucle
--mahalanobis-filter-tau p99     marca mahalanobis_pass (no descarta)
--mahalanobis-reject             descarta (leer finding 4 antes)
--select-by {last,glp,mahalanobis,random}      selección por ronda
--n-candidates N / --candidate-select-by ...   best-of-N
```

### Lo que queda abierto de diseño

- **`--guidance-scale 20.0` está sin validar** como punto de operación. La etapa 9 barre
  `0,1,5,20,40`, pero ese grid es una conjetura.
- **La variante guiada por una meta-neurona** (lo que pide el review) solo existe en
  `scripts/adhoc_guided_generation_scaled_prop.py`, sin pasar por `RunLogger`. La que está
  en el pipeline es la guiada por el **vector diff-of-means**.
- **A 650M hace falta su propio `mahalanobis.pt`**: el ajuste es d=320 y `run_steering.py`
  rechaza por dimensión. `fit_mahalanobis.py --config configs/esm650m_100m_4096_d24_steer.yaml`.

---

## 3. Mantenerse dentro del manifold "todo el rato" — las tres variantes

La pregunta original. Lo que hay ahora **no** es eso: es salir y volver (clamp → SDEdit
único a `t_start=0.7`). A t=0.7 se destruye el 70% de la señal, así que la reparación es en
buena parte regresión al modo del prior — de ahí el drift fijo a α=0 (+1.15 ΔGRAVY, Leu
+5.9pp).

- **A. Guidance dentro del integrador** — ✅ implementado (etapa 9). Pero **sigue con
  `t_start=0.7`**, así que el drift del prior no desaparece por sí solo.
- **B. Pasos pequeños alternando edit y proyección** — ⬜ no implementado. Partir α en
  K=5–10 incrementos con SDEdit débil (`t_start` 0.1–0.2) tras cada uno. **Criterio de
  aceptación, y es el que decide la hipótesis:** re-correr α=0 y ver si el drift baja de
  +1.15 ΔGRAVY a ~0. Si no baja, la hipótesis (que el drift es regresión al prior por t
  alto) está muerta y no merece seguir.
- **C. Restringir la dirección al espacio tangente** — ⬜ no implementado. Proyectar `v`
  sobre el tangente local; estimador barato por diferencias finitas,
  `n̂ ∝ model(z+εv, t_pequeño) − model(z, t_pequeño)`. **Se valida sin generar nada**:
  `run_off_manifold_diagnostic` ya da diffusion loss vs α, y con `v` tangente la curva
  debería quedar plana. Minutos de GPU.

Ortogonal a las tres: ahora `correct_fn` solo toca posiciones enmascaradas, y el
re-embedding del round siguiente se lleva casi todo (~5% sobrevive, §19.3). "Todo el rato"
en el bucle de decodificación significa corregir **todas** las posiciones cada round, y
correr con `--mask-without-replacement`.

**Orden recomendado:** el diagnóstico de C primero (barato, decide si el edit es realmente
off-manifold), luego B como run principal, con A como brazo de comparación porque ya está.

---

## 4. Tres cosas del paper que NO necesitan GPU

Si la cadena está parada y hay que avanzar el paper, estos tres son re-análisis sobre
métricas ya guardadas (detalle en `docs/review_checklist.md`):

1. **Documentar el tamaño del banco de meta-neuronas** por concepto × representación.
   Ahora no aparece en ninguna parte, y acota si el submuestreo a 10.240 cambia algo.
2. **Falsification contra las cuatro representaciones**, no solo el SAE. Rehacer la lista
   de 15 conceptos k\*="never" exigiendo que GLP gane también a ESM FFN y residual stream.
   `Active site_Proton acceptor` ya se sabe que se cae (FFN 0.846 vs GLP 0.773). Mejor
   quitarlo nosotros.
3. **Correlacionar FD ratio con AUC de probing** y con divergencia de steering a lo largo
   del grid de profundidad. Si no correlaciona, la Sección 3.1 no es un resultado.

**Un atajo:** el punto del review sobre un segundo hook layer **no necesita extraer nada**.
El pool de Swiss-Prot ya tiene las capas **2, 4 y 6** (136,094,172 × 320 cada una).

**Y un aviso para no engañarse:** las dos propiedades nuevas **no** responden al punto del
review sobre una propiedad no composicional. Termoestabilidad y solubilidad son las dos
`compositional=True`, medias por residuo igual que GRAVY. Añaden ejes nuevos, no un test de
no-localidad.

---

## 5. Números para la sección de datos

Completo en `docs/unisteer_data.md`. Lo esencial:

| | |
|---|---|
| Swiss-Prot anotado `(reviewed:true)` | 575,748 |
| − longitud > 1022 | −18,483 |
| − accesiones de eval | −20,000 → 537,265 candidatos |
| − **homólogos de eval** (MMseqs2 ≥30% id, ≥80% cob. bidireccional) | **−157,266 = 29.3% de los candidatos** |
| **pool** | **379,999 proteínas / 136,094,172 residuos** |
| conceptos tras selección por defecto | **879** de 21,431 almacenados; 0.0415% densidad; 0.365 etiquetas/residuo |
| activaciones | `esm2_t6_8M`, capas 2/4/6, fp16 (136,094,172 × 320) |

Tres cosas reportables: (1) el filtro de homología quitó el **29.3%** de lo que ya había
pasado la exclusión por accesión — cualquier trabajo que solo excluya accesiones está
contaminado a ese ritmo; (2) los subtipos de Binding site vienen de `/ligand=` porque
InterPLM hardcodea `/note=` y deja sus 97 columnas `Binding site_*` **vacías**; (3) las
familias de provenance se guardan como **controles negativos** — un condicionamiento que
funcione igual sobre `Mutagenesis` que sobre `Binding site_ATP` no está leyendo biología.

---

## 6. Commits de esta sesión

```
0573efb  log por etapa en la cadena + reportar el código de salida
7f075dc  checklist de los reviews, con el estado verificado por punto
d0f5ee6  documentar pool, activaciones y filtros de etiquetas
e660fda  arreglar los dos bugs de la etapa 1 + length-match de termoestabilidad
c33717f  cadena autoencolada (acc_debug limita envíos, no ejecuciones)
77877fc  la cadena secuencial acc_debug del programa on-manifold
14788b9  cablear Mahalanobis, selección por el prior y guided en Exp B
7319523  steering dentro del integrador: sample_on_manifold_guided
e3b67b6  referencia Mahalanobis + región de confianza
9f9ca9f  registrar termoestabilidad y solubilidad
```

Tests: **82 pasan** (`pytest tests/ -q --ignore=tests/test_hook_parity.py`; el de
hook-parity es live y lento, no lo toqué).
