src <- "R/"      # the R functions of the first version of the paper (run from validation_against_R/)
source(paste0(src,"GKFP1_NEW.R")); source(paste0(src,"fuzeval.R")); source(paste0(src,"PrelevantAlpha.R")); source(paste0(src,"PrelevantCI.R"))
X <- as.matrix(read.csv("X.csv",header=FALSE)); y <- scan("y.csv",quiet=TRUE)
U0 <- as.matrix(read.csv("U0.csv",header=FALSE))
runif <- function(k, ...) as.vector(U0)      # feed the same initial partition to GKFP1
for (z in c(0, 1, 5)) {
  r <- GKFP1(X, c=6, m=2, zeta=z)            # authors' defaults (gamma = 1e-5)
  write.csv(r$V, sprintf("R_V_%g.csv",z), row.names=FALSE)
  write.csv(r$U, sprintf("R_U_%g.csv",z), row.names=FALSE)
  cat(sprintf("zeta=%g iter=%d obj=%.10f\n", z, r$iter, r$obj))
  beta <- fuzeval(X, r$V, r$M)
  P <- PrelevantAlpha(beta, y, 6, 0.41, r$M)$P
  pred <- apply(beta, 1, function(b) which.max(as.numeric(P %*% b)))
  P2 <- PrelevantCI(beta, y, 6, 1.5, r$M)$P
  pred2 <- apply(beta, 1, function(b) which.max(as.numeric(P2 %*% b)))
  write.csv(cbind(pred,pred2), sprintf("R_pred_%g.csv",z), row.names=FALSE)
}
