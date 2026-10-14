# Review checklist — derived from the three reviews

Ordered by what most moves the decision. The item text is the reviewers' own; the
`Estado:` lines underneath are what exists in this repo as of **2026-10-14**, verified
against the code rather than remembered, so an item can be ticked honestly.

---

## Bloqueantes (sin esto no pasa de workshop)

- [ ] **Control de capacidad en el probing.** Submuestrear el banco de meta-neuronas a
      10.240 candidatos (igualar al SAE) y reportar el margen con ese banco. Documentar el
      tamaño real del banco por concepto × representación — ahora no aparece en ninguna
      parte.
  - *Estado:* no empezado. El segundo punto (documentar el tamaño del banco) es barato y
    no necesita GPU; hacerlo primero acota si el submuestreo cambia algo.

- [ ] **Control de atribución.** Probar dos ablations con arquitectura idéntica: (a) GLP
      random-init sin entrenar, (b) mismo stack SwiGLU entrenado como autoencoder plano. Si
      el margen sobrevive solo con flow matching, la claim del lens es tuya; si no, lo que
      mide es profundidad no-lineal.
  - *Estado:* no empezado. (a) es casi gratis — mismo `GLPDenoiser`, sin cargar el
    checkpoint. (b) necesita un entrenamiento nuevo.

- [ ] **Falsification contra las cuatro representaciones, no solo el SAE.** Rehacer la lista
      de 15 conceptos k\*="never" exigiendo que GLP también gane a ESM FFN y residual
      stream. `Active site_Proton acceptor` se cae (FFN 0.846 vs GLP 0.773) y probablemente
      alguno más. Mejor que lo quites tú a que lo encuentre otro revisor.
  - *Estado:* no empezado. Es re-análisis sobre métricas ya existentes, no re-ejecución.

- [ ] **Al menos un brazo de steering a 650M.** Aunque sea solo diff-of-means en
      hydrophobicity, n reducido. Ahora mismo toda la mitad de editing vive en un host de 6
      capas con hook en la 4.
  - *Estado:* el config existe y está sin commitear — `configs/esm650m_100m_4096_d24_steer.yaml`
    (`esm2_t33_650M_UR50D`, capa 18, `activation_dim` 1280). No hay run. Ojo: un
    `mahalanobis.pt` ajustado a d=320 no sirve ahí y `run_steering.py` lo rechaza por
    dimensión — hace falta `fit_mahalanobis.py` con ese config.

---

## Alto valor (convierten un negativo en un positivo)

- [x] **Intervención dentro del sampler.** Clamp de una meta-neurona a un valor objetivo, o
      guiado por gradiente de la trayectoria de denoising. Es tu propio diagnóstico: si
      funciona, el paper deja de ser "caracterizamos un fallo" y pasa a ser un método. Es el
      experimento con mejor ratio esfuerzo/impacto que tienes.
  - *Estado:* **implementado, sin medir.** `sample_on_manifold_guided`
    (`glp_plm/diffusion/sampler.py`) + `--steer-mode guided` en `run_steering.py`
    (commits 7319523, 14788b9), con tests que verifican que `guidance_scale=0` reproduce
    SDEdit bit a bit y que el signo invierte el empuje. La variante guiada por **vector
    diff-of-means** está cableada en el pipeline; la guiada por **una meta-neurona** solo
    existe en `scripts/adhoc_guided_generation_scaled_prop.py`, sin pasar por `RunLogger`.
    Pendiente: la etapa 8 de la cadena (`hydro_guided`) y barrer `guidance_scale` — el 20.0
    por defecto no está validado. Marcado como hecho solo en código; **el resultado no
    existe todavía**.

- [ ] **Validar que FD mide algo.** Correlacionar FD ratio con AUC de probing y con
      divergencia de steering a lo largo del grid de profundidad. Si no correlaciona, la
      Sección 3.1 no es un resultado, es un apéndice de training.
  - *Estado:* no empezado. Es correlación entre métricas ya guardadas en los runs del grid
    de profundidad; no necesita GPU.

- [ ] **Un segundo hook layer en al menos un host**, aunque no haya SAE publicado para él
      (compara GLP vs FFN vs residual, sin SAE). Rompe la dependencia de "elegimos la capa
      que InterPLM liberó".
  - *Estado:* no empezado para probing. Nota: el pool de Swiss-Prot **ya tiene
    activaciones extraídas en las capas 2, 4 y 6** (`$GLP_DATA_ROOT/swissprot/pool/esm2_t6_8M/layer_{2,4,6}`,
    136,094,172 × 320 cada una) — ver `docs/unisteer_data.md`. La capa 2 o la 6 sirven como
    segundo hook sin re-extraer nada.

- [ ] **Una propiedad no composicional en diff-of-means.** GRAVY, carga e inestabilidad son
      todas funciones deterministas de frecuencias de residuos. Algo que requiera estructura
      no-local daría el test real.
  - *Estado:* **las dos propiedades añadidas hoy NO responden a esto.** Termoestabilidad
    (IVYWREL) y solubilidad (SWI ortogonalizado) son las dos `compositional=True` — medias
    por residuo, igual que GRAVY. Añaden ejes nuevos, no un test de no-localidad.
  - Dos matices sobre el enunciado del review, que conviene tener a mano al responder:
    inestabilidad **no** es función de frecuencias — es una suma sobre *dipéptidos* y está
    marcada `compositional=False` en el registro. Pero la conclusión del review sobrevive:
    `scripts/analyze_instability_mechanism.py` separa en forma cerrada la parte específica
    de orden y da **6%, IC 95% [−2%, 13%]** — un nulo acotado. O sea, tenemos la medición
    que el reviewer asume ausente, y dice lo que él sospecha. Lo que falta sigue siendo un
    target genuinamente no-local.

- [ ] **Algo de autointerp sobre los leads.** Aunque sean 5 conceptos: qué activa la
      meta-neurona, test causal mínimo. "Promising leads for discovery" con solo un AUC es
      lo que 7Kqp llama entregar un ranking en vez de un descubrimiento.
  - *Estado:* hay andamiaje — `scripts/auto_interp_metaneurons.py` y
    `scripts/prep_manifold_autointerp.py` — sin resultados para los leads. El test causal
    mínimo puede reusar `--steer-mode guided` sobre la meta-neurona, que es el mismo
    operador del punto de arriba.

---

## Lo que NO está en esta lista pero está en marcha

Por si al rellenar el paper hace falta saber qué hay además de lo que piden los reviews:

- Termoestabilidad y solubilidad registradas como propiedades steerables (commit 9f9ca9f).
- Mahalanobis como referencia barata de on-manifoldness + región de confianza
  (e3b67b6), ajustada sobre el store real: p99/p50 = 3.01 frente a ~1.1 gaussiano.
- Selección por el prior (por ronda y best-of-N) con su control aleatorio (14788b9).
- `docs/unisteer_data.md`: pool, activaciones y filtros de etiquetas, con los números
  para la sección de datos.
- La cadena `acc_debug` de 15 etapas (`scripts/cluster/chain_manifold_experiments.sh`);
  etapas 0–2 hechas, la 3 en adelante sin lanzar.
