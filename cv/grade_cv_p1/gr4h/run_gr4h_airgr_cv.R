# GR4H (airGR) por fold: calibracao de Michel, criterio NSE, 1 ano (8.760 h) de aquecimento,
# corrida continua. Adaptado de scripts/gr4h/run_gr4h_airgr.R do repo do Paper 1 (S6).
# Uso: Rscript run_gr4h_airgr_cv.R <entrada.csv> <pasta_saida>
# Entrada: Dates,P,E,Qcal,Qobs_all (mm/h; Qcal so nas horas de treino fora da pulse_mask).
# Saida: sim_continua.csv (Qsim em mm/h, corrida inteira apos o aquecimento) e params_r.txt.
suppressPackageStartupMessages(library(airGR))
args <- commandArgs(trailingOnly = TRUE)
input_csv <- args[1]; out_dir <- args[2]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
df <- read.csv(input_csv)
df$DatesR <- as.POSIXct(df$Dates, tz = "UTC", format = "%Y-%m-%d %H:%M:%S")
stopifnot(!any(is.na(df$DatesR)), !any(is.na(df$P)), !any(is.na(df$E)))
cat(sprintf("serie: %s a %s | %d h | Qcal valida: %d h\n", min(df$DatesR), max(df$DatesR),
            nrow(df), sum(!is.na(df$Qcal))))
n_warm <- 365L * 24L
idx_warm <- seq_len(n_warm)
idx_run  <- (n_warm + 1L):nrow(df)
InputsModel <- CreateInputsModel(FUN_MOD = RunModel_GR4H, DatesR = df$DatesR,
                                 Precip = df$P, PotEvap = df$E)
RunOptions <- CreateRunOptions(FUN_MOD = RunModel_GR4H, InputsModel = InputsModel,
                               IndPeriod_WarmUp = idx_warm, IndPeriod_Run = idx_run)
InputsCrit <- CreateInputsCrit(FUN_CRIT = ErrorCrit_NSE, InputsModel = InputsModel,
                               RunOptions = RunOptions, Obs = df$Qcal[idx_run])
CalibOptions <- CreateCalibOptions(FUN_MOD = RunModel_GR4H, FUN_CALIB = Calibration_Michel)
t0 <- Sys.time()
OutputsCalib <- Calibration_Michel(InputsModel = InputsModel, RunOptions = RunOptions,
                                   InputsCrit = InputsCrit, CalibOptions = CalibOptions,
                                   FUN_MOD = RunModel_GR4H)
tcal <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
Param <- OutputsCalib$ParamFinalR
cat("Parametros X1 a X4:\n"); print(Param)
cat(sprintf("NSE calibracao: %.6f | tempo %.1f s\n", OutputsCalib$CritFinal, tcal))
Out <- RunModel_GR4H(InputsModel = InputsModel, RunOptions = RunOptions, Param = Param)
write.csv(data.frame(Dates = format(df$DatesR[idx_run], "%Y-%m-%d %H:%M:%S"), Qsim_mm = Out$Qsim),
          file.path(out_dir, "sim_continua.csv"), row.names = FALSE)
writeLines(c(sprintf("X1=%.9g", Param[1]), sprintf("X2=%.9g", Param[2]),
             sprintf("X3=%.9g", Param[3]), sprintf("X4=%.9g", Param[4]),
             sprintf("NSE_cal=%.6f", OutputsCalib$CritFinal), sprintf("tempo_s=%.2f", tcal)),
           file.path(out_dir, "params_r.txt"))
