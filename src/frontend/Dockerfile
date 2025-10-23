FROM nginx:latest
LABEL authors="cornet.benjamin"

WORKDIR /usr/share/nginx/html

COPY post.html .
COPY avatar-creator.html .

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
