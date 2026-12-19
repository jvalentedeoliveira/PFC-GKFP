
GKFP1 <- function(X, c, m = 2, zeta = 0,
                  focal = "media",
                  FP_custom = NULL,
                  max.iter = 100,
                  epsilon = 1e-5,
                  gamma = 1e-5,
                  fp_height = 1) {
  
  X <- as.matrix(X)
  storage.mode(X) <- "double"
  
  n <- nrow(X)
  p <- ncol(X)
  
  if (m <= 1) stop("m deve ser maior que 1.")
  if (zeta < 0) stop("zeta deve ser nao negativo.")
  if (c < 2 || c > n) stop("Numero de clusters invalido.")
  
  # ---------------------------------------------------------
  # 1. DEFINICAO DO PONTO FOCAL
  # ---------------------------------------------------------
  
  FP_base <- switch(
    focal,
    
    "media" = colMeans(X),
    
    "extremo" = {
      media <- colMeans(X)
      distancias <- apply(X, 1, function(x)
        sum((x - media)^2))
      X[which.max(distancias), ]
    },
    
    "custom" = {
      if (is.null(FP_custom))
        stop("Informe FP_custom.")
      FP_custom
    },
    
    stop("Opcao invalida para focal.")
  )
  
  # ---------------------------------------------------------
  # 2. ESPACO ORIGINAL OU AUMENTADO
  # ---------------------------------------------------------
  
  if (zeta > 0) {
    
    X_work <- cbind(X, 0)
    
    if (length(FP_base) == p) {
      FP_work <- c(FP_base, fp_height)
    } else if (length(FP_base) == p + 1) {
      FP_work <- FP_base
    } else {
      stop("FP_custom deve possuir d ou d+1 coordenadas.")
    }
    
  } else {
    
    X_work <- X
    FP_work <- NULL
    
  }
  
  q <- ncol(X_work)
  
  # ---------------------------------------------------------
  # 3. INICIALIZACAO DAS PERTINENCIAS
  # ---------------------------------------------------------
  
  U <- matrix(runif(n * c), nrow = n, ncol = c)
  U <- U / rowSums(U)
  
  iter <- 0
  obj_func_old <- Inf
  
  # ---------------------------------------------------------
  # 4. ALGORITMO ITERATIVO GKFP
  # ---------------------------------------------------------
  
  repeat {
    
    iter <- iter + 1
    
    U_m <- U^m
    soma_U <- colSums(U_m)
    
    # Atualizacao dos prototipos
    V_work <- t(U_m) %*% X_work
    
    if (zeta > 0) {
      
      V_work <- V_work +
        matrix(zeta * FP_work,
               nrow = c,
               ncol = q,
               byrow = TRUE)
      
      V_work <- sweep(
        V_work,
        1,
        soma_U + zeta,
        "/"
      )
      
    } else {
      
      V_work <- sweep(
        V_work,
        1,
        soma_U,
        "/"
      )
      
    }
    
    # -------------------------------------------------------
    # 5. MATRIZES DE COVARIANCIA E METRICAS
    # -------------------------------------------------------
    
    F_list <- vector("list", c)
    M_list <- vector("list", c)
    
    for (k in seq_len(c)) {
      
      S_k <- matrix(0, q, q)
      
      for (i in seq_len(n)) {
        
        diff <- X_work[i, ] - V_work[k, ]
        
        S_k <- S_k +
          U_m[i, k] * tcrossprod(diff)
        
      }
      
      if (zeta > 0) {
        
        diff_FP <- FP_work - V_work[k, ]
        
        S_k <- S_k +
          zeta * tcrossprod(diff_FP)
        
      }
      
      # Normalização incluindo o peso do ponto focal
      F_k <- S_k / (soma_U[k] + zeta)
      
      F_k <- F_k + gamma * diag(q)
      
      det_F <- det(F_k)
      
      if (!is.finite(det_F) || det_F <= 0)
        stop("Matriz de covariancia nao positiva definida.")
      
      M_k <- (det_F^(1 / q)) * solve(F_k)
      
      F_list[[k]] <- F_k
      M_list[[k]] <- M_k
      
    }
    
    # -------------------------------------------------------
    # 6. CALCULO DAS DISTANCIAS
    # -------------------------------------------------------
    
    D <- matrix(0, nrow = n, ncol = c)
    
    for (k in seq_len(c)) {
      
      for (i in seq_len(n)) {
        
        diff <- X_work[i, ] - V_work[k, ]
        
        D[i, k] <- as.numeric(
          t(diff) %*% M_list[[k]] %*% diff
        )
        
      }
      
    }
    
    # -------------------------------------------------------
    # 7. ATUALIZACAO DAS PERTINENCIAS
    # -------------------------------------------------------
    
    for (i in seq_len(n)) {
      
      zero_dist <- which(D[i, ] < .Machine$double.eps)
      
      if (length(zero_dist) > 0) {
        
        U[i, ] <- 0
        U[i, zero_dist] <- 1 / length(zero_dist)
        
      } else {
        
        pesos <- D[i, ]^(-1 / (m - 1))
        U[i, ] <- pesos / sum(pesos)
        
      }
      
    }
    
    # -------------------------------------------------------
    # 8. FUNCAO OBJETIVO
    # -------------------------------------------------------
    
    obj_func <- sum(U_m * D)
    
    if (zeta > 0) {
      
      for (k in seq_len(c)) {
        
        diff_FP <- FP_work - V_work[k, ]
        
        obj_func <- obj_func +
          zeta * as.numeric(
            t(diff_FP) %*% M_list[[k]] %*% diff_FP
          )
        
      }
      
    }
    
    # -------------------------------------------------------
    # 9. CRITERIO DE PARADA
    # -------------------------------------------------------
    
    if (abs(obj_func - obj_func_old) < epsilon ||
        iter >= max.iter) {
      break
    }
    
    obj_func_old <- obj_func
    
  }
  
  # ---------------------------------------------------------
  # 10. RESULTADOS E PROJECAO
  # ---------------------------------------------------------
  
  V <- V_work[, 1:p, drop = FALSE]
  
  F_array <- array(NA, dim = c(q, q, c))
  M_array <- array(NA, dim = c(q, q, c))
  
  for (k in seq_len(c)) {
    F_array[, , k] <- F_list[[k]]
    M_array[, , k] <- M_list[[k]]
  }
  
  # ---------------------------------------------------------
  # 11. PROJECAO DAS MATRIZES METRICAS
  # ---------------------------------------------------------
  
  # Projetar M para as dimensoes originais
  M_proj <- M_array[1:p, 1:p, , drop = FALSE]
  
  # ---------------------------------------------------------
  # 12. RETORNO
  # ---------------------------------------------------------
  
  return(list(
    U = U,
    V = V,
    V_aug = V_work,
    FP = FP_work,
    
    F = F_array,
    M = M_proj,
    
    M_aug = M_array,
    
    iter = iter,
    obj = obj_func
  ))
  
}