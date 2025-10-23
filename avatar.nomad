job "sae5-projet" {
  datacenters = ["dc1"]

  group "sae5" {
    network {
      port "backend" { to = 5005 }
      port "frontend" { to = 80 }
    }

    task "backend" {
      driver = "docker"
      config {
        image = "reg.chez-wam.info/sae5-backend-benjamin:latest"
        ports = ["backend"]
      }
      env {
        PYTHONUNBUFFERED = "1"
      }
      resources {
        cpu    = 500
        memory = 1024
      }
    }

    task "frontend" {
      driver = "docker"
      config {
        image = "reg.chez-wam.info/sae5-frontend-benjamin:latest"
        ports = ["frontend"]
      }
      resources {
        cpu    = 250
        memory = 256
      }
    }
  }
}
