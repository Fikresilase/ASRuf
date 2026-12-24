limit_req zone=requests burst=60 nodelay;
limit_req zone=login burst=4 nodelay;
limit_req zone=logins burst=20 nodelay;
limit_req zone=uploads burst=4 nodelay;
limit_req zone=web_uploads burst=10 nodelay;
limit_conn connections 20;
# Uploads in flight share the API's 1 GB /tmp, so 8 x 92 MB must fit.
limit_conn sending 3;
limit_conn sending_all 8;
proxy_pass http://$backend;
proxy_http_version 1.1;
proxy_request_buffering off;
proxy_buffering off;
proxy_read_timeout 120s;
proxy_set_header Host asruf;
proxy_set_header X-Https $https_mark;
proxy_set_header Cf-Access-Jwt-Assertion "";
proxy_hide_header Server;
